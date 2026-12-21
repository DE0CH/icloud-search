//! OpenRouter embeddings (`qwen/qwen3-embedding-8b`, 512-dim matching precomputed iCloud vectors)
//! and cross-encoder reranker (`cohere/rerank-4-fast`).

use crate::query_parse::normalize_f32;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const DEFAULT_EMBED_MODEL: &str = "qwen/qwen3-embedding-8b";
pub const DEFAULT_EMBED_DIMS: usize = 512;
pub const DEFAULT_RERANK_MODEL: &str = "cohere/rerank-4-fast";
pub const DEFAULT_OPENROUTER_BASE: &str = "https://openrouter.ai/api/v1";

const QUERY_INSTRUCT: &str = "Instruct: Given a search query, retrieve files from a personal cloud drive (documents, scans, photos, videos) whose content or name matches the query\nQuery: ";

#[derive(Debug, Clone)]
pub struct OpenRouterClient {
    http: Client,
    api_key: String,
    base_url: String,
    pub embed_model: String,
    pub embed_dims: usize,
    pub rerank_model: String,
}

#[derive(Debug)]
pub struct OpenRouterError {
    pub message: String,
    pub billing: bool,
}

impl std::fmt::Display for OpenRouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for OpenRouterError {}

#[derive(Serialize)]
struct EmbedReq<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
}

#[derive(Deserialize)]
struct EmbedResp {
    data: Option<Vec<EmbedItem>>,
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct EmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Serialize)]
struct RerankReq<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [String],
    top_n: usize,
}

#[derive(Deserialize)]
struct RerankResp {
    results: Option<Vec<RerankItem>>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RerankItem {
    pub index: usize,
    pub relevance_score: f64,
}

impl OpenRouterClient {
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("OPENROUTER_API")
            .ok()
            .filter(|s| !s.is_empty())?;
        let base_url = std::env::var("OPENROUTER_BASE")
            .unwrap_or_else(|_| DEFAULT_OPENROUTER_BASE.to_string())
            .trim_end_matches('/')
            .to_string();
        let embed_model =
            std::env::var("EMBED_MODEL").unwrap_or_else(|_| DEFAULT_EMBED_MODEL.to_string());
        let embed_dims = std::env::var("EMBED_DIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_EMBED_DIMS);
        let rerank_model =
            std::env::var("RERANK_MODEL").unwrap_or_else(|_| DEFAULT_RERANK_MODEL.to_string());

        let http = Client::builder()
            .user_agent("icloud-search/0.1")
            .build()
            .ok()?;

        Some(Self {
            http,
            api_key,
            base_url,
            embed_model,
            embed_dims,
            rerank_model,
        })
    }

    async fn post_json<TReq: Serialize, TResp: for<'de> Deserialize<'de>>(
        &self,
        path: &str,
        body: &TReq,
        tries: usize,
        timeout: Duration,
    ) -> std::result::Result<TResp, OpenRouterError> {
        let url = format!("{}{path}", self.base_url);
        let mut last_err = OpenRouterError {
            message: "no attempts".into(),
            billing: false,
        };
        for attempt in 0..tries {
            let resp = self
                .http
                .post(&url)
                .bearer_auth(&self.api_key)
                .timeout(timeout)
                .json(body)
                .send()
                .await;
            match resp {
                Ok(r) => {
                    let status = r.status();
                    let text = r.text().await.unwrap_or_default();
                    if status.is_success() {
                        match serde_json::from_str::<TResp>(&text) {
                            Ok(parsed) => return Ok(parsed),
                            Err(e) => {
                                last_err = OpenRouterError {
                                    message: format!(
                                        "{path} json parse: {e}: {}",
                                        &text[..text.len().min(200)]
                                    ),
                                    billing: false,
                                };
                            }
                        }
                    } else {
                        let billing = status.as_u16() == 402;
                        let err = OpenRouterError {
                            message: format!(
                                "{path} -> HTTP {}: {}",
                                status.as_u16(),
                                &text[..text.len().min(200)]
                            ),
                            billing,
                        };
                        if matches!(status.as_u16(), 400..=403) {
                            return Err(err);
                        }
                        last_err = err;
                    }
                }
                Err(e) => {
                    last_err = OpenRouterError {
                        message: format!("{path} network: {e}"),
                        billing: false,
                    };
                }
            }
            if attempt + 1 < tries {
                tokio::time::sleep(Duration::from_millis(800 * (1u64 << attempt.min(3)))).await;
            }
        }
        Err(last_err)
    }

    pub async fn embed_query(&self, query: &str) -> std::result::Result<Vec<f32>, OpenRouterError> {
        let input = vec![format!("{QUERY_INSTRUCT}{query}")];
        let req = EmbedReq {
            model: &self.embed_model,
            input: &input,
            dimensions: self.embed_dims,
        };
        let resp: EmbedResp = self
            .post_json("/embeddings", &req, 2, Duration::from_secs(25))
            .await?;
        if let Some(err) = resp.error {
            return Err(OpenRouterError {
                message: err.to_string(),
                billing: false,
            });
        }
        let mut items = resp.data.unwrap_or_default();
        items.sort_by_key(|x| x.index);
        items
            .into_iter()
            .next()
            .map(|x| normalize_f32(&x.embedding))
            .ok_or_else(|| OpenRouterError {
                message: "empty embedding response".into(),
                billing: false,
            })
    }

    pub async fn rerank(
        &self,
        query: &str,
        docs: &[String],
        top_n: usize,
    ) -> std::result::Result<Vec<RerankItem>, OpenRouterError> {
        let req = RerankReq {
            model: &self.rerank_model,
            query,
            documents: docs,
            top_n,
        };
        let resp: RerankResp = self
            .post_json("/rerank", &req, 2, Duration::from_secs(20))
            .await?;
        if let Some(err) = resp.error {
            return Err(OpenRouterError {
                message: err.to_string(),
                billing: false,
            });
        }
        Ok(resp.results.unwrap_or_default())
    }
}
