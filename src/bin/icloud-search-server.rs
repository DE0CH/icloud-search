//! Stateless iCloud Search HTTP server (behind Cloudflare Access at the edge).
//!
//! Authentication is enforced exclusively by Cloudflare Access before traffic reaches this
//! backend (NetworkPolicy allows ingress only from cloudflared). Zero DELETE endpoints exist.

use anyhow::{Context, Result};
use axum::extract::{Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use icloud_search::db::{ICloudDb, SearchParams};
use icloud_search::openrouter::OpenRouterClient;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::signal;

const INDEX_HTML: &str = include_str!("../web/index.html");

#[derive(Clone)]
struct AppState {
    db: ICloudDb,
    draining: Arc<AtomicBool>,
    progress: Arc<tokio::sync::Mutex<Option<(std::time::Instant, Value)>>>,
}

#[derive(Deserialize)]
struct FileQuery {
    path: String,
}

fn parse_bool(v: Option<&str>, default: bool) -> bool {
    match v {
        None | Some("") => default,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    }
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

async fn ui_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

// Serialize cache misses per replica so many open dashboards share one aggregate query.
async fn progress(State(st): State<AppState>) -> Response {
    let mut cache = st.progress.lock().await;
    if cache
        .as_ref()
        .is_none_or(|(when, _)| when.elapsed() >= Duration::from_secs(20))
    {
        match sqlx::query_scalar::<_, Value>(include_str!("../progress.sql"))
            .fetch_one(&st.db.pool)
            .await
        {
            Ok(data) => *cache = Some((std::time::Instant::now(), data)),
            Err(err) => {
                tracing::warn!(%err, "progress query failed");
                return json_err(StatusCode::SERVICE_UNAVAILABLE, "Progress unavailable");
            }
        }
    }
    (
        [(header::CACHE_CONTROL, "private, no-store")],
        Json(&cache.as_ref().unwrap().1),
    )
        .into_response()
}

async fn healthz() -> Json<Value> {
    Json(json!({ "ok": true }))
}

async fn readyz(State(st): State<AppState>) -> Response {
    if st.draining.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ready": false, "draining": true })),
        )
            .into_response();
    }
    match sqlx::query_scalar::<_, i32>("SELECT 1")
        .fetch_one(&st.db.pool)
        .await
    {
        Ok(_) => (
            StatusCode::OK,
            Json(json!({ "ready": true, "draining": false })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ready": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn status_handler(State(st): State<AppState>) -> Response {
    match st.db.status().await {
        Ok(v) => Json(v).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn search_handler(
    State(st): State<AppState>,
    Query(raw): Query<HashMap<String, String>>,
) -> Response {
    let q = raw.get("q").cloned().unwrap_or_default();
    if q.trim().is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "query parameter `q` is required");
    }
    let params = SearchParams {
        q,
        limit: raw.get("limit").and_then(|s| s.parse().ok()),
        kind: raw.get("kind").filter(|s| !s.is_empty()).cloned(),
        ext: raw.get("ext").filter(|s| !s.is_empty()).cloned(),
        under: raw.get("under").filter(|s| !s.is_empty()).cloned(),
        after: raw.get("after").filter(|s| !s.is_empty()).cloned(),
        before: raw.get("before").filter(|s| !s.is_empty()).cloned(),
        mode: raw.get("mode").filter(|s| !s.is_empty()).cloned(),
        rerank: Some(parse_bool(raw.get("rerank").map(String::as_str), true)),
        full: Some(parse_bool(raw.get("full").map(String::as_str), false)),
    };
    match st.db.search(&params).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn file_handler(State(st): State<AppState>, Query(q): Query<FileQuery>) -> Response {
    if q.path.trim().is_empty() {
        return json_err(
            StatusCode::BAD_REQUEST,
            "query parameter `path` is required",
        );
    }
    match st.db.get_file(&q.path).await {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => json_err(StatusCode::NOT_FOUND, "file not found"),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn trigger_relist(State(st): State<AppState>) -> Response {
    let ts = chrono::Utc::now().to_rfc3339();
    match st.db.set_kv("relist_requested_at", &ts).await {
        Ok(_) => (
            StatusCode::ACCEPTED,
            Json(json!({ "ok": true, "queued": true, "requestedAt": ts })),
        )
            .into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn trigger_retry(State(st): State<AppState>) -> Response {
    let ts = chrono::Utc::now().to_rfc3339();
    match st.db.set_kv("retry_requested_at", &ts).await {
        Ok(_) => (
            StatusCode::ACCEPTED,
            Json(json!({ "ok": true, "queued": true, "requestedAt": ts })),
        )
            .into_response(),
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "icloud_search=info,info".into()),
        )
        .init();

    let database_url = std::env::var("DATABASE_URL").context("DATABASE_URL is required")?;
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8091);
    let drain_ms: u64 = std::env::var("DRAIN_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6000);

    let openrouter = OpenRouterClient::from_env();
    let db = ICloudDb::connect(&database_url, openrouter).await?;
    db.migrate().await?;

    let draining = Arc::new(AtomicBool::new(false));
    let state = AppState {
        db,
        draining: draining.clone(),
        progress: Default::default(),
    };

    let app = axum::Router::new()
        .route("/", get(ui_index))
        .route("/progress", get(|| async { Html(include_str!("../web/progress.html")) }))
        .route("/archivo.woff2", get(|| async {
            ([(header::CONTENT_TYPE, "font/woff2")], include_bytes!("../web/archivo.woff2").as_slice())
        }))
        .route("/v1/progress", get(progress))
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/ready", get(readyz))
        // Canonical /v1 routes + legacy aliases (zero DELETE endpoints by design)
        .route("/v1/search", get(search_handler))
        .route("/search", get(search_handler))
        .route("/v1/files", get(file_handler))
        .route("/file", get(file_handler))
        .route("/v1/status", get(status_handler))
        .route("/status", get(status_handler))
        .route("/v1/relist", post(trigger_relist))
        .route("/relist", post(trigger_relist))
        .route("/v1/retry", post(trigger_retry))
        .route("/retry", post(trigger_retry))
        .layer(axum::middleware::from_fn_with_state(
            draining.clone(),
            |State(draining): State<Arc<AtomicBool>>, req, next: axum::middleware::Next| async move {
                let mut resp = next.run(req).await;
                if draining.load(Ordering::Relaxed) {
                    resp.headers_mut()
                        .insert(header::CONNECTION, HeaderValue::from_static("close"));
                }
                resp
            },
        ))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    tracing::info!("icloud-search-server listening on {addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;

    let drain_flag = draining.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let ctrl_c = async {
                let _ = signal::ctrl_c().await;
            };
            #[cfg(unix)]
            let terminate = async {
                if let Ok(mut sig) = signal::unix::signal(signal::unix::SignalKind::terminate()) {
                    sig.recv().await;
                }
            };
            #[cfg(not(unix))]
            let terminate = std::future::pending::<()>();
            tokio::select! {
                _ = ctrl_c => {},
                _ = terminate => {},
            }
            tracing::info!(
                "shutdown signal received; marking not ready and draining for {drain_ms}ms"
            );
            drain_flag.store(true, Ordering::Relaxed);
            tokio::time::sleep(Duration::from_millis(drain_ms)).await;
        })
        .await?;

    Ok(())
}
