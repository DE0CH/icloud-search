//! PostgreSQL 18 + pgvector (`halfvec(512)`) data layer for `icloud-search`:
//! - 3-leg concurrent hybrid search (filename/folder + content FTS + pgvector HNSW) -> per-file RRF -> Cohere rerank
//! - File metadata + full extracted chunk lookup
//! - Index status / spend / health summary
//! - High-speed bulk `COPY` migration from legacy `icloud-index.db` SQLite backup with post-load HNSW/GIN indexing

use crate::openrouter::{
    DEFAULT_EMBED_DIMS, DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, OpenRouterClient,
};
use crate::query_parse::{
    ParsedQuery, build_snippet, cjk_space, dedup_note, name_tokens, parse_query, pg_clean,
    pg_clean_opt, rrf_fuse_files,
};
use anyhow::{Context, Result};
use half::f16;
use pgvector::HalfVector;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Postgres, QueryBuilder, Row};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;

const LEG_LIMIT: i64 = 150;
const RERANK_HEAD: usize = 30;
const FTS_INNER_CAP: i64 = 2500;

#[derive(Clone)]
pub struct ICloudDb {
    pub pool: PgPool,
    pub openrouter: Option<OpenRouterClient>,
    pub embed_model: String,
    pub embed_dims: usize,
    pub rerank_model: String,
    qcache: Arc<RwLock<HashMap<String, Vec<f32>>>>,
}

#[derive(Debug, Default, Deserialize)]
pub struct SearchParams {
    pub q: String,
    pub limit: Option<usize>,
    pub kind: Option<String>,
    pub ext: Option<String>,
    pub under: Option<String>,
    pub after: Option<String>,
    pub before: Option<String>,
    pub mode: Option<String>,
    pub rerank: Option<bool>,
    pub full: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct SearchHit {
    pub file_id: i64,
    pub path: String,
    pub kind: String,
    pub ext: Option<String>,
    pub size: i64,
    pub mtime: Option<String>,
    pub state: String,
    pub note: Option<String>,
    pub score: f64,
    pub via: Vec<&'static str>,
    pub part: Option<String>,
    pub src: Option<String>,
    pub snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub mode: String,
    pub reranked: bool,
    pub total: usize,
    #[serde(rename = "tookMs")]
    pub took_ms: u64,
    pub timing: HashMap<&'static str, u64>,
    pub notes: Vec<String>,
    pub terms: Vec<String>,
    pub hits: Vec<SearchHit>,
}

struct FileMetaRow {
    id: i64,
    path: String,
    kind: String,
    ext: Option<String>,
    size: i64,
    mtime: Option<String>,
    state: String,
    note: Option<String>,
}

struct ChunkPreviewRow {
    file_id: i64,
    part: Option<String>,
    src: String,
    text: String,
}

impl ICloudDb {
    pub async fn connect(database_url: &str, openrouter: Option<OpenRouterClient>) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(16)
            .acquire_timeout(Duration::from_secs(15))
            .connect(database_url)
            .await
            .context("connecting to PostgreSQL")?;

        let embed_model = openrouter
            .as_ref()
            .map(|o| o.embed_model.clone())
            .unwrap_or_else(|| DEFAULT_EMBED_MODEL.to_string());
        let embed_dims = openrouter
            .as_ref()
            .map(|o| o.embed_dims)
            .unwrap_or(DEFAULT_EMBED_DIMS);
        let rerank_model = openrouter
            .as_ref()
            .map(|o| o.rerank_model.clone())
            .unwrap_or_else(|| DEFAULT_RERANK_MODEL.to_string());

        Ok(Self {
            pool,
            openrouter,
            embed_model,
            embed_dims,
            rerank_model,
            qcache: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    pub async fn migrate(&self) -> Result<()> {
        sqlx::migrate!("./migrations")
            .run(&self.pool)
            .await
            .context("running database migrations")
    }

    pub async fn set_kv(&self, k: &str, v: &str) -> Result<()> {
        sqlx::query(
            "INSERT INTO kv (k, v) VALUES ($1, $2) ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v",
        )
        .bind(k)
        .bind(v)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn status(&self) -> Result<Value> {
        let state_rows = sqlx::query(
            "SELECT state, COUNT(*)::bigint AS cnt, COALESCE(SUM(size), 0)::bigint AS bytes FROM files GROUP BY state",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut by_state = serde_json::Map::new();
        let mut total_files: i64 = 0;
        let mut total_bytes: i64 = 0;
        for r in state_rows {
            let st: String = r.get("state");
            let cnt: i64 = r.get("cnt");
            let b: i64 = r.get("bytes");
            total_files += cnt;
            total_bytes += b;
            by_state.insert(st, json!({ "files": cnt, "bytes": b }));
        }

        let kind_rows = sqlx::query(
            "SELECT kind, COUNT(*)::bigint AS cnt, SUM(CASE WHEN state = 'done' THEN 1 ELSE 0 END)::bigint AS done FROM files GROUP BY kind",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut by_kind = serde_json::Map::new();
        for r in kind_rows {
            let k: String = r.get("kind");
            let cnt: i64 = r.get("cnt");
            let done: i64 = r.get("done");
            by_kind.insert(k, json!({ "total": cnt, "done": done }));
        }

        let chunk_rows =
            sqlx::query("SELECT src, COUNT(*)::bigint AS cnt FROM chunks GROUP BY src")
                .fetch_all(&self.pool)
                .await?;
        let mut chunks_by_src = serde_json::Map::new();
        let mut total_chunks: i64 = 0;
        for r in chunk_rows {
            let src: String = r.get("src");
            let cnt: i64 = r.get("cnt");
            total_chunks += cnt;
            chunks_by_src.insert(src, json!(cnt));
        }

        let vectors: i64 = sqlx::query_scalar("SELECT COUNT(*)::bigint FROM embeddings")
            .fetch_one(&self.pool)
            .await?;
        let aicache_count: i64 = sqlx::query_scalar("SELECT COUNT(*)::bigint FROM aicache")
            .fetch_one(&self.pool)
            .await?;

        let kv_rows = sqlx::query("SELECT k, v FROM kv WHERE k IN ('ai_spent', 'embed_spent', 'last_list', 'notice:budget','index_worker','index_scan','indexer_spent')")
            .fetch_all(&self.pool)
            .await?;
        let mut kv_map: HashMap<String, Option<String>> = HashMap::new();
        for r in kv_rows {
            kv_map.insert(r.get("k"), r.get("v"));
        }

        let state = |key: &str| {
            kv_map
                .get(key)
                .and_then(|v| serde_json::from_str::<Value>(v.as_deref()?).ok())
                .unwrap_or(Value::Null)
        };
        let worker = state("index_worker");
        let scan = state("index_scan");
        let active = worker["at"]
            .as_str()
            .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
            .is_some_and(|t| chrono::Utc::now().signed_duration_since(t).num_seconds() < 900)
            && worker["state"] != "budget-paused";
        let ai_spent: f64 = kv_map
            .get("ai_spent")
            .and_then(|v| v.as_deref())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let embed_spent: f64 = kv_map
            .get("embed_spent")
            .and_then(|v| v.as_deref())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let last_list: Value = kv_map
            .get("last_list")
            .and_then(|v| v.as_deref())
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);

        Ok(json!({
            "ok": true,
            "files": total_files,
            "totalBytes": total_bytes,
            "byState": by_state,
            "byKind": by_kind,
            "chunks": total_chunks,
            "chunksBySrc": chunks_by_src,
            "vectors": vectors,
            "aicache": aicache_count,
            "aiSpentUsd": (ai_spent * 10000.0).round() / 10000.0,
            "embedSpentUsd": (embed_spent * 10000.0).round() / 10000.0,
            "lastList": last_list,
            "embedModel": self.embed_model,
            "embedDims": self.embed_dims,
            "rerankModel": self.rerank_model,
            "indexingEnabled": active,
            "worker": worker,
            "scan": scan,
            "indexerSpentUsd": kv_map.get("indexer_spent").and_then(|s| s.as_deref()?.parse::<f64>().ok()),
        }))
    }

    pub async fn get_file(&self, path: &str) -> Result<Option<Value>> {
        let row = sqlx::query(
            r#"
            SELECT id, path, fid, size, mtime, ext, kind, state, note, error, extracted_at, cost
            FROM files
            WHERE path = $1
            "#,
        )
        .bind(path.trim_start_matches('/'))
        .fetch_optional(&self.pool)
        .await?;

        let Some(f) = row else {
            return Ok(None);
        };
        let fid: i64 = f.get("id");
        let chunks = sqlx::query(
            "SELECT id, part, src, text FROM chunks WHERE file_id = $1 ORDER BY id ASC",
        )
        .bind(fid)
        .fetch_all(&self.pool)
        .await?;

        let chunk_list: Vec<Value> = chunks
            .into_iter()
            .map(|c| {
                json!({
                    "id": c.get::<i64, _>("id"),
                    "part": c.get::<Option<String>, _>("part"),
                    "src": c.get::<String, _>("src"),
                    "text": c.get::<String, _>("text"),
                })
            })
            .collect();

        Ok(Some(json!({
            "id": fid,
            "path": f.get::<String, _>("path"),
            "icloudId": f.get::<Option<String>, _>("fid"),
            "size": f.get::<i64, _>("size"),
            "mtime": f.get::<Option<String>, _>("mtime"),
            "ext": f.get::<Option<String>, _>("ext"),
            "kind": f.get::<String, _>("kind"),
            "state": f.get::<String, _>("state"),
            "note": f.get::<Option<String>, _>("note"),
            "error": f.get::<Option<String>, _>("error"),
            "extractedAt": f.get::<Option<String>, _>("extracted_at"),
            "costUsd": f.get::<f64, _>("cost"),
            "chunkCount": chunk_list.len(),
            "chunks": chunk_list,
        })))
    }

    /// 3-leg concurrent hybrid search (names + content + semantic) -> per-file RRF -> Cohere rerank.
    pub async fn search(&self, params: &SearchParams) -> Result<SearchResponse> {
        let t0 = std::time::Instant::now();
        let mode = params.mode.as_deref().unwrap_or("hybrid");
        let limit = params.limit.unwrap_or(10).clamp(1, 50);
        let want_rerank = params.rerank.unwrap_or(true);
        let full = params.full.unwrap_or(false);

        let pq = parse_query(&params.q);
        let mut timing: HashMap<&'static str, u64> = HashMap::new();
        let mut notes: Vec<String> = Vec::new();

        // Run all 3 legs concurrently via tokio::join!
        let names_fut = async {
            let t = std::time::Instant::now();
            let res = if mode == "semantic" {
                Ok(Vec::new())
            } else {
                self.names_leg(&pq, params).await
            };
            (res, t.elapsed().as_millis() as u64)
        };

        let content_fut = async {
            let t = std::time::Instant::now();
            let res = if mode == "semantic" {
                Ok(Vec::new())
            } else {
                self.content_leg(&pq, params).await
            };
            (res, t.elapsed().as_millis() as u64)
        };

        let semantic_fut = async {
            let mut emb_ms = 0u64;
            let mut sem_ms = 0u64;
            if mode == "keyword" {
                return (Ok(Vec::new()), emb_ms, sem_ms, None::<String>);
            }
            let Some(or) = &self.openrouter else {
                return (
                    Ok(Vec::new()),
                    emb_ms,
                    sem_ms,
                    Some("semantic leg disabled (OPENROUTER_API unset)".to_string()),
                );
            };
            let te = std::time::Instant::now();
            let qv_res = {
                let cached = self.qcache.read().await.get(&params.q).cloned();
                match cached {
                    Some(v) => Ok(v),
                    None => match or.embed_query(&params.q).await {
                        Ok(v) => {
                            let mut w = self.qcache.write().await;
                            if w.len() > 200 {
                                w.clear();
                            }
                            w.insert(params.q.clone(), v.clone());
                            Ok(v)
                        }
                        Err(e) => Err(e),
                    },
                }
            };
            emb_ms = te.elapsed().as_millis() as u64;
            match qv_res {
                Ok(qv) => {
                    let ts = std::time::Instant::now();
                    let res = self.semantic_leg(&qv, params).await;
                    sem_ms = ts.elapsed().as_millis() as u64;
                    (res, emb_ms, sem_ms, None)
                }
                Err(e) => (
                    Ok(Vec::new()),
                    emb_ms,
                    sem_ms,
                    Some(format!("semantic leg unavailable: {e}")),
                ),
            }
        };

        let ((names_res, names_ms), (content_res, content_ms), (sem_res, emb_ms, sem_ms, sem_note)) =
            tokio::join!(names_fut, content_fut, semantic_fut);

        timing.insert("names", names_ms);
        timing.insert("content", content_ms);
        if mode != "keyword" {
            timing.insert("embed", emb_ms);
            timing.insert("semantic", sem_ms);
        }
        if let Some(n) = sem_note {
            notes.push(n);
        }

        let names_ids = names_res?;
        let content_pairs = content_res?;
        let sem_pairs = match sem_res {
            Ok(v) => v,
            Err(e) => {
                notes.push(format!("semantic query failed: {e}"));
                Vec::new()
            }
        };

        let content_ids: Vec<i64> = content_pairs.iter().map(|(fid, _)| *fid).collect();
        let sem_ids: Vec<i64> = sem_pairs.iter().map(|(fid, _)| *fid).collect();

        // Map file_id -> best matching chunk_id (prefer content hit, fallback to semantic hit)
        let mut best_chunk_id: HashMap<i64, i64> = HashMap::new();
        for &(fid, cid) in &content_pairs {
            best_chunk_id.entry(fid).or_insert(cid);
        }
        for &(fid, cid) in &sem_pairs {
            best_chunk_id.entry(fid).or_insert(cid);
        }

        let names_set: HashSet<i64> = names_ids.iter().copied().collect();
        let content_set: HashSet<i64> = content_ids.iter().copied().collect();
        let sem_set: HashSet<i64> = sem_ids.iter().copied().collect();

        let ranked = rrf_fuse_files(&names_ids, &content_ids, &sem_ids, !pq.phrases.is_empty());
        let total = ranked.len();
        let mut head: Vec<(i64, f64)> = ranked.into_iter().take(limit.max(RERANK_HEAD)).collect();

        let head_fids: Vec<i64> = head.iter().map(|(fid, _)| *fid).collect();
        let file_map = self.fetch_files_by_ids(&head_fids).await?;
        head.retain(|(fid, _)| file_map.contains_key(fid));

        // Fetch matched chunks (or first chunk for name-only hits)
        let matched_cids: Vec<i64> = head
            .iter()
            .filter_map(|(fid, _)| best_chunk_id.get(fid).copied())
            .collect();
        let mut chunk_by_file = self.fetch_chunks_by_ids(&matched_cids).await?;
        let missing_chunk_fids: Vec<i64> = head
            .iter()
            .map(|(fid, _)| *fid)
            .filter(|fid| !chunk_by_file.contains_key(fid))
            .collect();
        if !missing_chunk_fids.is_empty() {
            let firsts = self.fetch_first_chunks(&missing_chunk_fids).await?;
            chunk_by_file.extend(firsts);
        }

        // Cross-encoder rerank
        let mut reranked = false;
        if want_rerank
            && mode != "keyword"
            && head.len() > 1
            && let Some(or) = &self.openrouter
        {
            let tr = std::time::Instant::now();
            let part_len = head.len().min(RERANK_HEAD);
            let docs: Vec<String> = head[..part_len]
                .iter()
                .map(|(fid, _)| {
                    let f = &file_map[fid];
                    let body = chunk_by_file
                        .get(fid)
                        .map(|c| c.text.as_str())
                        .unwrap_or("");
                    format!("File: {}\n{}", f.path, body)
                        .chars()
                        .take(2400)
                        .collect()
                })
                .collect();
            match or.rerank(&params.q, &docs, part_len).await {
                Ok(rr) => {
                    timing.insert("rerank", tr.elapsed().as_millis() as u64);
                    let mut top: Vec<(i64, f64)> = rr
                        .into_iter()
                        .filter_map(|x| {
                            let (fid, _) = head.get(x.index)?;
                            Some((*fid, x.relevance_score))
                        })
                        .collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let got: HashSet<i64> = top.iter().map(|(fid, _)| *fid).collect();
                    for item in head.drain(..) {
                        if !got.contains(&item.0) {
                            top.push(item);
                        }
                    }
                    head = top;
                    reranked = true;
                }
                Err(e) => notes.push(format!("rerank unavailable: {e}")),
            }
        }

        let hits: Vec<SearchHit> = head
            .into_iter()
            .take(limit)
            .filter_map(|(fid, score)| {
                let f = file_map.get(&fid)?;
                let ch = chunk_by_file.get(&fid);
                let mut via = Vec::new();
                if names_set.contains(&fid) {
                    via.push("name");
                }
                if content_set.contains(&fid) {
                    via.push("content");
                }
                if sem_set.contains(&fid) {
                    via.push("semantic");
                }
                let snippet = match ch {
                    Some(c) => build_snippet(&c.text, &pq.highlight, 300),
                    None => String::new(),
                };
                Some(SearchHit {
                    file_id: f.id,
                    path: f.path.clone(),
                    kind: f.kind.clone(),
                    ext: f.ext.clone(),
                    size: f.size,
                    mtime: f.mtime.clone(),
                    state: f.state.clone(),
                    note: f.note.clone(),
                    score: (score * 10000.0).round() / 10000.0,
                    via,
                    part: ch.and_then(|c| c.part.clone()),
                    src: ch.map(|c| c.src.clone()),
                    snippet,
                    text: full.then(|| ch.map(|c| c.text.clone()).unwrap_or_default()),
                })
            })
            .collect();

        Ok(SearchResponse {
            query: params.q.clone(),
            mode: mode.to_string(),
            reranked,
            total,
            took_ms: t0.elapsed().as_millis() as u64,
            timing,
            notes,
            terms: pq.highlight,
            hits,
        })
    }

    async fn names_leg(&self, pq: &ParsedQuery, params: &SearchParams) -> Result<Vec<i64>> {
        let Some(tsq_all) = pq.tsquery_all() else {
            return Ok(Vec::new());
        };
        let all = self.run_names_fts(&tsq_all, params, LEG_LIMIT).await?;
        if all.len() >= LEG_LIMIT as usize || pq.words.len() <= 1 {
            return Ok(all);
        }
        let Some(tsq_any) = pq.tsquery_any() else {
            return Ok(all);
        };
        let any = self.run_names_fts(&tsq_any, params, LEG_LIMIT).await?;
        let mut seen: HashSet<i64> = all.iter().copied().collect();
        let mut out = all;
        for fid in any {
            if seen.insert(fid) {
                out.push(fid);
                if out.len() >= LEG_LIMIT as usize {
                    break;
                }
            }
        }
        Ok(out)
    }

    async fn run_names_fts(
        &self,
        tsq: &str,
        params: &SearchParams,
        limit: i64,
    ) -> Result<Vec<i64>> {
        let mut qb: QueryBuilder<Postgres> = QueryBuilder::new(
            "WITH cand AS (SELECT f.id, f.name_tsv FROM files f WHERE f.name_tsv @@ to_tsquery('simple', ",
        );
        qb.push_bind(tsq);
        qb.push(")");
        push_file_filters(&mut qb, params);
        qb.push(" LIMIT ");
        qb.push_bind(FTS_INNER_CAP);
        qb.push(") SELECT id FROM cand ORDER BY ts_rank_cd(name_tsv, to_tsquery('simple', ");
        qb.push_bind(tsq);
        qb.push(")) DESC LIMIT ");
        qb.push_bind(limit);
        Ok(qb.build_query_scalar::<i64>().fetch_all(&self.pool).await?)
    }

    async fn content_leg(
        &self,
        pq: &ParsedQuery,
        params: &SearchParams,
    ) -> Result<Vec<(i64, i64)>> {
        let Some(tsq_all) = pq.tsquery_all() else {
            return Ok(Vec::new());
        };
        let all = self.run_content_fts(&tsq_all, params, LEG_LIMIT).await?;
        if all.len() >= LEG_LIMIT as usize || pq.words.len() <= 1 {
            return Ok(all);
        }
        let Some(tsq_any) = pq.tsquery_any() else {
            return Ok(all);
        };
        let any = self.run_content_fts(&tsq_any, params, LEG_LIMIT).await?;
        let mut seen: HashSet<i64> = all.iter().map(|(fid, _)| *fid).collect();
        let mut out = all;
        for (fid, cid) in any {
            if seen.insert(fid) {
                out.push((fid, cid));
                if out.len() >= LEG_LIMIT as usize {
                    break;
                }
            }
        }
        Ok(out)
    }

    async fn run_content_fts(
        &self,
        tsq: &str,
        params: &SearchParams,
        limit: i64,
    ) -> Result<Vec<(i64, i64)>> {
        let mut qb: QueryBuilder<Postgres> = QueryBuilder::new(
            "WITH cand AS (SELECT c.id, c.file_id, c.tsv FROM chunks c JOIN files f ON f.id = c.file_id WHERE c.tsv @@ to_tsquery('simple', ",
        );
        qb.push_bind(tsq);
        qb.push(")");
        push_file_filters(&mut qb, params);
        qb.push(" LIMIT ");
        qb.push_bind(FTS_INNER_CAP);
        qb.push("), ranked AS (SELECT id, file_id, ts_rank_cd(tsv, to_tsquery('simple', ");
        qb.push_bind(tsq);
        qb.push(")) AS r FROM cand) SELECT file_id, id FROM (SELECT DISTINCT ON (file_id) file_id, id, r FROM ranked ORDER BY file_id, r DESC) dedup ORDER BY r DESC LIMIT ");
        qb.push_bind(limit);
        let rows = qb.build().fetch_all(&self.pool).await?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get::<i64, _>("file_id"), r.get::<i64, _>("id")))
            .collect())
    }

    /// Two-step guaranteed-HNSW semantic leg:
    /// 1) Pure HNSW nearest-neighbor scan on `embeddings` (~15-30ms across 1.05M vectors)
    /// 2) Resolve matching `chunks` + `files` (applying optional file filters) and pick best chunk per file
    async fn semantic_leg(&self, qvec: &[f32], params: &SearchParams) -> Result<Vec<(i64, i64)>> {
        let hv = HalfVector::from_f32_slice(qvec);
        let has_filters = params.kind.is_some()
            || params.ext.is_some()
            || params.under.is_some()
            || params.after.is_some()
            || params.before.is_some();
        let knn_k: i64 = if has_filters { 600 } else { 220 };

        let mut qb: QueryBuilder<Postgres> =
            QueryBuilder::new("WITH knn AS (SELECT content_hash, (vec <=> ");
        qb.push_bind(hv);
        qb.push(") AS dist FROM embeddings ORDER BY vec <=> ");
        qb.push_bind(HalfVector::from_f32_slice(qvec));
        qb.push(" LIMIT ");
        qb.push_bind(knn_k);
        qb.push(") SELECT file_id, id FROM (SELECT DISTINCT ON (c.file_id) c.file_id, c.id, knn.dist FROM knn JOIN chunks c ON c.content_hash = knn.content_hash JOIN files f ON f.id = c.file_id WHERE 1=1");
        push_file_filters(&mut qb, params);
        qb.push(" ORDER BY c.file_id, knn.dist ASC) best ORDER BY dist ASC LIMIT ");
        qb.push_bind(LEG_LIMIT);

        let rows = qb.build().fetch_all(&self.pool).await?;
        Ok(rows
            .into_iter()
            .map(|r| (r.get::<i64, _>("file_id"), r.get::<i64, _>("id")))
            .collect())
    }

    async fn fetch_files_by_ids(&self, ids: &[i64]) -> Result<HashMap<i64, FileMetaRow>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = sqlx::query(
            "SELECT id, path, kind, ext, size, mtime, state, note FROM files WHERE id = ANY($1)",
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let row = FileMetaRow {
                    id: r.get("id"),
                    path: r.get("path"),
                    kind: r.get("kind"),
                    ext: r.get("ext"),
                    size: r.get("size"),
                    mtime: r.get("mtime"),
                    state: r.get("state"),
                    note: r.get("note"),
                };
                (row.id, row)
            })
            .collect())
    }

    async fn fetch_chunks_by_ids(&self, ids: &[i64]) -> Result<HashMap<i64, ChunkPreviewRow>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = sqlx::query("SELECT file_id, part, src, text FROM chunks WHERE id = ANY($1)")
            .bind(ids)
            .fetch_all(&self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let row = ChunkPreviewRow {
                    file_id: r.get("file_id"),
                    part: r.get("part"),
                    src: r.get("src"),
                    text: r.get("text"),
                };
                (row.file_id, row)
            })
            .collect())
    }

    async fn fetch_first_chunks(&self, file_ids: &[i64]) -> Result<HashMap<i64, ChunkPreviewRow>> {
        if file_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = sqlx::query(
            "SELECT DISTINCT ON (file_id) file_id, part, src, text FROM chunks WHERE file_id = ANY($1) ORDER BY file_id, id ASC",
        )
        .bind(file_ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let row = ChunkPreviewRow {
                    file_id: r.get("file_id"),
                    part: r.get("part"),
                    src: r.get("src"),
                    text: r.get("text"),
                };
                (row.file_id, row)
            })
            .collect())
    }

    /// High-speed bulk `COPY` migration from legacy `icloud-index.db` (784k files, 1.75M chunks,
    /// 1.05M halfvec(512) embeddings, 45.8k aicache, kv). Drops secondary indexes before bulk load
    /// and builds HNSW + GIN indexes in one optimal pass afterward ($0.00 re-spend).
    pub async fn migrate_from_sqlite(&self, sqlite_path: &Path, reset: bool) -> Result<Value> {
        let t0 = std::time::Instant::now();
        let existing_files: i64 = sqlx::query_scalar("SELECT COUNT(*)::bigint FROM files")
            .fetch_one(&self.pool)
            .await?;
        if existing_files > 0 && !reset {
            anyhow::bail!(
                "target database already has {existing_files} files; pass --reset to truncate and re-import cleanly"
            );
        }

        let sconn = rusqlite::Connection::open_with_flags(
            sqlite_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .with_context(|| format!("opening SQLite db {}", sqlite_path.display()))?;

        let mut pg = self.pool.acquire().await?;

        eprintln!(
            "migrate-sqlite: truncating tables and dropping secondary indexes for fast bulk COPY..."
        );
        sqlx::query(
            "TRUNCATE TABLE chunks, files, embeddings, aicache, kv RESTART IDENTITY CASCADE",
        )
        .execute(&mut *pg)
        .await?;
        for stmt in [
            "ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_file_id_fkey",
            "DROP INDEX IF EXISTS idx_files_fid",
            "DROP INDEX IF EXISTS idx_files_queue",
            "DROP INDEX IF EXISTS idx_files_kind_state",
            "DROP INDEX IF EXISTS idx_files_name_tsv",
            "DROP INDEX IF EXISTS idx_chunks_file",
            "DROP INDEX IF EXISTS idx_chunks_hash",
            "DROP INDEX IF EXISTS idx_chunks_tsv",
            "DROP INDEX IF EXISTS idx_embeddings_hnsw",
        ] {
            sqlx::query(stmt).execute(&mut *pg).await?;
        }

        // 1. Copy `kv`
        let mut kv_count = 0usize;
        {
            let mut copy = pg.copy_in_raw("COPY kv (k, v) FROM STDIN").await?;
            let mut stmt = sconn.prepare("SELECT k, v FROM kv")?;
            let mut rows = stmt.query([])?;
            let mut buf = String::with_capacity(8192);
            while let Some(r) = rows.next()? {
                let k: String = pg_clean(&r.get::<_, String>(0)?);
                let v: Option<String> = pg_clean_opt(r.get::<_, Option<String>>(1)?.as_deref());
                copy_field(&mut buf, Some(&k));
                buf.push('\t');
                copy_field(&mut buf, v.as_deref());
                buf.push('\n');
                kv_count += 1;
            }
            if !buf.is_empty() {
                copy.send(buf.as_bytes()).await?;
            }
            copy.finish().await?;
        }
        eprintln!(
            "migrate-sqlite: kv copied ({kv_count}) in {:.1}s",
            t0.elapsed().as_secs_f64()
        );

        // 2. Copy `aicache`
        let mut aicache_count = 0usize;
        {
            let mut copy = pg
                .copy_in_raw("COPY aicache (ckey, stage, result) FROM STDIN")
                .await?;
            let mut stmt = sconn.prepare("SELECT ckey, stage, result FROM aicache")?;
            let mut rows = stmt.query([])?;
            let mut buf = String::with_capacity(2 * 1024 * 1024);
            while let Some(r) = rows.next()? {
                let ckey = pg_clean(&r.get::<_, String>(0)?);
                let stage = pg_clean(&r.get::<_, String>(1)?);
                let result = pg_clean(&r.get::<_, String>(2)?);
                copy_field(&mut buf, Some(&ckey));
                buf.push('\t');
                copy_field(&mut buf, Some(&stage));
                buf.push('\t');
                copy_field(&mut buf, Some(&result));
                buf.push('\n');
                aicache_count += 1;
                if buf.len() >= 1024 * 1024 {
                    copy.send(buf.as_bytes()).await?;
                    buf.clear();
                }
            }
            if !buf.is_empty() {
                copy.send(buf.as_bytes()).await?;
            }
            copy.finish().await?;
        }
        eprintln!(
            "migrate-sqlite: aicache copied ({aicache_count}) in {:.1}s",
            t0.elapsed().as_secs_f64()
        );

        // 3. Copy `files` via TEMP staging table (batched so RAM stays bounded)
        sqlx::query(
            r#"
            CREATE TEMP TABLE tmp_files (
                id BIGINT,
                path TEXT,
                fid TEXT,
                size BIGINT,
                mtime TEXT,
                ext TEXT,
                kind TEXT,
                state TEXT,
                prio INT,
                tries INT,
                error TEXT,
                note TEXT,
                ckey TEXT,
                extracted_at TEXT,
                cost DOUBLE PRECISION,
                seen TEXT,
                name_txt TEXT,
                dir_txt TEXT
            )
            "#,
        )
        .execute(&mut *pg)
        .await?;

        let mut files_count = 0usize;
        {
            let mut stmt = sconn.prepare(
                "SELECT id, path, fid, size, mtime, ext, kind, state, prio, tries, error, note, ckey, extracted_at, cost, seen FROM files ORDER BY id",
            )?;
            let mut rows = stmt.query([])?;
            let mut done = false;
            while !done {
                let mut batch_rows = 0usize;
                let mut copy = pg
                    .copy_in_raw(
                        "COPY tmp_files (id, path, fid, size, mtime, ext, kind, state, prio, tries, error, note, ckey, extracted_at, cost, seen, name_txt, dir_txt) FROM STDIN",
                    )
                    .await?;
                let mut buf = String::with_capacity(2 * 1024 * 1024);
                while batch_rows < 50_000 {
                    match rows.next()? {
                        None => {
                            done = true;
                            break;
                        }
                        Some(r) => {
                            let id: i64 = r.get(0)?;
                            let path = pg_clean(&r.get::<_, String>(1)?);
                            let fid = pg_clean_opt(r.get::<_, Option<String>>(2)?.as_deref());
                            let size: i64 = r.get::<_, Option<i64>>(3)?.unwrap_or(0);
                            let mtime = pg_clean_opt(r.get::<_, Option<String>>(4)?.as_deref());
                            let ext = pg_clean_opt(r.get::<_, Option<String>>(5)?.as_deref());
                            let kind = pg_clean(
                                r.get::<_, Option<String>>(6)?.as_deref().unwrap_or("other"),
                            );
                            let state = pg_clean(
                                r.get::<_, Option<String>>(7)?.as_deref().unwrap_or("new"),
                            );
                            let prio: i32 = r.get::<_, Option<i32>>(8)?.unwrap_or(5);
                            let tries: i32 = r.get::<_, Option<i32>>(9)?.unwrap_or(0);
                            let error = pg_clean_opt(r.get::<_, Option<String>>(10)?.as_deref());
                            let note = dedup_note(r.get::<_, Option<String>>(11)?.as_deref());
                            let ckey = pg_clean_opt(r.get::<_, Option<String>>(12)?.as_deref());
                            let extracted_at =
                                pg_clean_opt(r.get::<_, Option<String>>(13)?.as_deref());
                            let cost: f64 = r.get::<_, Option<f64>>(14)?.unwrap_or(0.0);
                            let seen = pg_clean_opt(r.get::<_, Option<String>>(15)?.as_deref());
                            let (name_txt, dir_txt) = name_tokens(&path);

                            let _ = write!(buf, "{id}\t");
                            copy_field(&mut buf, Some(&path));
                            buf.push('\t');
                            copy_field(&mut buf, fid.as_deref());
                            let _ = write!(buf, "\t{size}\t");
                            copy_field(&mut buf, mtime.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, ext.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, Some(&kind));
                            buf.push('\t');
                            copy_field(&mut buf, Some(&state));
                            let _ = write!(buf, "\t{prio}\t{tries}\t");
                            copy_field(&mut buf, error.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, note.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, ckey.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, extracted_at.as_deref());
                            let _ = write!(buf, "\t{cost}\t");
                            copy_field(&mut buf, seen.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, Some(&name_txt));
                            buf.push('\t');
                            copy_field(&mut buf, Some(&dir_txt));
                            buf.push('\n');

                            batch_rows += 1;
                            files_count += 1;
                            if buf.len() >= 1024 * 1024 {
                                copy.send(buf.as_bytes()).await?;
                                buf.clear();
                            }
                        }
                    }
                }
                if !buf.is_empty() {
                    copy.send(buf.as_bytes()).await?;
                }
                copy.finish().await?;

                if batch_rows > 0 {
                    sqlx::query(
                        r#"
                        INSERT INTO files (id, path, fid, size, mtime, ext, kind, state, prio, tries, error, note, ckey, extracted_at, cost, seen, name_tsv)
                        SELECT id, path, fid, size, mtime, ext, kind, state, prio, tries, error, note, ckey, extracted_at, cost, seen,
                               setweight(to_tsvector('simple', name_txt), 'A') || setweight(to_tsvector('simple', dir_txt), 'B')
                        FROM tmp_files
                        "#,
                    )
                    .execute(&mut *pg)
                    .await?;
                    sqlx::query("TRUNCATE tmp_files").execute(&mut *pg).await?;
                    eprintln!(
                        "migrate-sqlite: files loaded {files_count} ({:.1}s)",
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
        }
        sqlx::query("DROP TABLE tmp_files")
            .execute(&mut *pg)
            .await?;

        // 4. Copy `chunks` via TEMP staging table in 40k batches
        sqlx::query(
            r#"
            CREATE TEMP TABLE tmp_chunks (
                id BIGINT,
                file_id BIGINT,
                part TEXT,
                src TEXT,
                text TEXT,
                content_hash TEXT,
                spaced_text TEXT
            )
            "#,
        )
        .execute(&mut *pg)
        .await?;

        let mut chunks_count = 0usize;
        {
            let mut stmt = sconn
                .prepare("SELECT id, file_id, part, src, text, hash FROM chunks ORDER BY id")?;
            let mut rows = stmt.query([])?;
            let mut done = false;
            while !done {
                let mut batch_rows = 0usize;
                let mut copy = pg
                    .copy_in_raw(
                        "COPY tmp_chunks (id, file_id, part, src, text, content_hash, spaced_text) FROM STDIN",
                    )
                    .await?;
                let mut buf = String::with_capacity(4 * 1024 * 1024);
                while batch_rows < 40_000 {
                    match rows.next()? {
                        None => {
                            done = true;
                            break;
                        }
                        Some(r) => {
                            let id: i64 = r.get(0)?;
                            let file_id: i64 = r.get(1)?;
                            let part = pg_clean_opt(r.get::<_, Option<String>>(2)?.as_deref());
                            let src = pg_clean(&r.get::<_, String>(3)?);
                            let text = pg_clean(&r.get::<_, String>(4)?);
                            let hash = pg_clean(&r.get::<_, String>(5)?);
                            let spaced = cjk_space(&text);

                            let _ = write!(buf, "{id}\t{file_id}\t");
                            copy_field(&mut buf, part.as_deref());
                            buf.push('\t');
                            copy_field(&mut buf, Some(&src));
                            buf.push('\t');
                            copy_field(&mut buf, Some(&text));
                            buf.push('\t');
                            copy_field(&mut buf, Some(&hash));
                            buf.push('\t');
                            copy_field(&mut buf, Some(&spaced));
                            buf.push('\n');

                            batch_rows += 1;
                            chunks_count += 1;
                            if buf.len() >= 2 * 1024 * 1024 {
                                copy.send(buf.as_bytes()).await?;
                                buf.clear();
                            }
                        }
                    }
                }
                if !buf.is_empty() {
                    copy.send(buf.as_bytes()).await?;
                }
                copy.finish().await?;

                if batch_rows > 0 {
                    sqlx::query(
                        r#"
                        INSERT INTO chunks (id, file_id, part, src, text, content_hash, tsv)
                        SELECT id, file_id, part, src, text, content_hash, to_tsvector('simple', spaced_text)
                        FROM tmp_chunks
                        "#,
                    )
                    .execute(&mut *pg)
                    .await?;
                    sqlx::query("TRUNCATE tmp_chunks").execute(&mut *pg).await?;
                    if chunks_count.is_multiple_of(200_000) || done {
                        eprintln!(
                            "migrate-sqlite: chunks loaded {chunks_count} ({:.1}s)",
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
            }
        }
        sqlx::query("DROP TABLE tmp_chunks")
            .execute(&mut *pg)
            .await?;

        // 5. Copy `embeddings` directly via `COPY embeddings (content_hash, vec) FROM STDIN`
        let mut emb_count = 0usize;
        {
            let mut copy = pg
                .copy_in_raw("COPY embeddings (content_hash, vec) FROM STDIN")
                .await?;
            let mut stmt = sconn.prepare("SELECT hash, vec FROM emb")?;
            let mut rows = stmt.query([])?;
            let mut buf = String::with_capacity(4 * 1024 * 1024);
            while let Some(r) = rows.next()? {
                let hash = pg_clean(&r.get::<_, String>(0)?);
                let blob: Vec<u8> = r.get(1)?;
                if blob.len() != DEFAULT_EMBED_DIMS * 2 {
                    continue;
                }
                copy_field(&mut buf, Some(&hash));
                buf.push_str("\t[");
                for (i, ch) in blob.as_chunks::<2>().0.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    let v = f16::from_le_bytes(*ch).to_f32();
                    let safe_v = if v.is_finite() { v } else { 0.0 };
                    let _ = write!(buf, "{safe_v:.6}");
                }
                buf.push_str("]\n");
                emb_count += 1;
                if buf.len() >= 2 * 1024 * 1024 {
                    copy.send(buf.as_bytes()).await?;
                    buf.clear();
                }
                if emb_count.is_multiple_of(200_000) {
                    eprintln!(
                        "migrate-sqlite: embeddings streamed {emb_count} ({:.1}s)",
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
            if !buf.is_empty() {
                copy.send(buf.as_bytes()).await?;
            }
            copy.finish().await?;
        }
        eprintln!(
            "migrate-sqlite: embeddings copied ({emb_count}) in {:.1}s",
            t0.elapsed().as_secs_f64()
        );

        // 6. Reset sequences, restore FK, build all indexes cleanly with generous maintenance_work_mem
        eprintln!("migrate-sqlite: resetting sequences and building indexes (GIN + HNSW)...");
        sqlx::query("SELECT setval(pg_get_serial_sequence('files', 'id'), COALESCE((SELECT MAX(id) FROM files), 1))")
            .execute(&mut *pg)
            .await?;
        sqlx::query("SELECT setval(pg_get_serial_sequence('chunks', 'id'), COALESCE((SELECT MAX(id) FROM chunks), 1))")
            .execute(&mut *pg)
            .await?;
        sqlx::query("ALTER TABLE chunks ADD CONSTRAINT chunks_file_id_fkey FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE")
            .execute(&mut *pg)
            .await?;
        sqlx::query("SET statement_timeout = 0")
            .execute(&mut *pg)
            .await?;
        let maint_mem = std::env::var("MIGRATE_MAINTENANCE_WORK_MEM")
            .ok()
            .filter(|v| v.len() <= 16 && v.bytes().all(|b| b.is_ascii_alphanumeric()))
            .unwrap_or_else(|| "1GB".to_string());
        sqlx::query("SELECT set_config('maintenance_work_mem', $1, false)")
            .bind(&maint_mem)
            .execute(&mut *pg)
            .await?;
        eprintln!("migrate-sqlite: maintenance_work_mem={maint_mem}");

        for (label, ddl) in [
            ("idx_files_fid", "CREATE INDEX idx_files_fid ON files (fid)"),
            (
                "idx_files_queue",
                "CREATE INDEX idx_files_queue ON files (state, prio, mtime)",
            ),
            (
                "idx_files_kind_state",
                "CREATE INDEX idx_files_kind_state ON files (kind, state)",
            ),
            (
                "idx_files_name_tsv",
                "CREATE INDEX idx_files_name_tsv ON files USING GIN (name_tsv)",
            ),
            (
                "idx_chunks_file",
                "CREATE INDEX idx_chunks_file ON chunks (file_id)",
            ),
            (
                "idx_chunks_hash",
                "CREATE INDEX idx_chunks_hash ON chunks (content_hash)",
            ),
            (
                "idx_chunks_tsv",
                "CREATE INDEX idx_chunks_tsv ON chunks USING GIN (tsv)",
            ),
            (
                "idx_embeddings_hnsw",
                "CREATE INDEX idx_embeddings_hnsw ON embeddings USING hnsw (vec halfvec_cosine_ops) WITH (m = 16, ef_construction = 64)",
            ),
        ] {
            let ti = std::time::Instant::now();
            eprintln!("migrate-sqlite: building {label}...");
            sqlx::query(ddl).execute(&mut *pg).await?;
            eprintln!(
                "migrate-sqlite: built {label} in {:.1}s",
                ti.elapsed().as_secs_f64()
            );
        }

        eprintln!("migrate-sqlite: running ANALYZE...");
        sqlx::query("ANALYZE files, chunks, embeddings, aicache, kv")
            .execute(&mut *pg)
            .await?;

        Ok(json!({
            "files": files_count,
            "chunks": chunks_count,
            "embeddings": emb_count,
            "aicache": aicache_count,
            "kv": kv_count,
            "elapsedSeconds": t0.elapsed().as_secs(),
        }))
    }
}

fn copy_field(buf: &mut String, val: Option<&str>) {
    let Some(s) = val else {
        buf.push_str("\\N");
        return;
    };
    for c in s.chars() {
        match c {
            '\\' => buf.push_str("\\\\"),
            '\t' => buf.push_str("\\t"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\0' => {}
            other => buf.push(other),
        }
    }
}

fn push_file_filters(qb: &mut QueryBuilder<Postgres>, params: &SearchParams) {
    if let Some(kind_csv) = &params.kind {
        let kinds: Vec<String> = kind_csv
            .split(',')
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_string)
            .collect();
        if !kinds.is_empty() {
            qb.push(" AND f.kind = ANY(");
            qb.push_bind(kinds);
            qb.push(")");
        }
    }
    if let Some(ext_csv) = &params.ext {
        let exts: Vec<String> = ext_csv
            .split(',')
            .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|e| !e.is_empty())
            .collect();
        if !exts.is_empty() {
            qb.push(" AND f.ext = ANY(");
            qb.push_bind(exts);
            qb.push(")");
        }
    }
    if let Some(under) = &params.under {
        let trimmed = under.trim().trim_matches('/');
        if !trimmed.is_empty() {
            let escaped = trimmed
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_");
            qb.push(" AND (f.path = ");
            qb.push_bind(trimmed.to_string());
            qb.push(" OR f.path LIKE ");
            qb.push_bind(format!("{escaped}/%"));
            qb.push(" ESCAPE '\\')");
        }
    }
    if let Some(after) = &params.after
        && !after.is_empty()
    {
        qb.push(" AND f.mtime >= ");
        qb.push_bind(after.clone());
    }
    if let Some(before) = &params.before
        && !before.is_empty()
    {
        qb.push(" AND f.mtime <= ");
        qb.push_bind(format!("{before}T99"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_field_escapes_special_chars_and_nulls() {
        let mut s = String::new();
        copy_field(&mut s, None);
        assert_eq!(s, "\\N");
        s.clear();
        copy_field(&mut s, Some("a\\b\tc\nd\re\0f"));
        assert_eq!(s, "a\\\\b\\tc\\nd\\ref");
    }
}
