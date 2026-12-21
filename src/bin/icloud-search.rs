//! `icloud-search` CLI — hybrid filename/content/semantic search, file text inspection,
//! status, and one-shot SQLite bulk migration into PostgreSQL.
//!
//! Authenticates to https://icloud.deyaochen.com via Cloudflare Access Service Token headers
//! (`ICLOUD_SEARCH_ACCESS_ID` / `ICLOUD_SEARCH_ACCESS_SECRET`), stored in OpenBao at
//! `secret/sensitive/icloud-search` (approval-gated).

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use icloud_search::db::ICloudDb;
use reqwest::Client;
use serde_json::Value;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "icloud-search",
    version,
    about = "Search Deyao's iCloud Drive index"
)]
struct Cli {
    #[arg(
        long,
        env = "ICLOUD_SEARCH_URL",
        default_value = "https://icloud.deyaochen.com"
    )]
    url: String,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Hybrid filename + content + semantic search across iCloud Drive
    Search {
        query: String,
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        ext: Option<String>,
        #[arg(long)]
        under: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
        #[arg(long, default_value = "hybrid")]
        mode: String,
        #[arg(long)]
        no_rerank: bool,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        json: bool,
    },
    /// Show metadata and all extracted text chunks for a file path
    File {
        path: String,
        #[arg(long)]
        json: bool,
    },
    /// Show index counts, spend, and health status
    Status,
    /// One-shot bulk COPY migration from legacy icloud-index.db SQLite backup into PostgreSQL
    MigrateSqlite {
        #[arg(long)]
        sqlite: PathBuf,
        #[arg(long, env = "DATABASE_URL")]
        database_url: String,
        /// Truncate existing tables before importing
        #[arg(long)]
        reset: bool,
    },
}

fn require_cf_access_token() -> Result<(String, String)> {
    let id = std::env::var("ICLOUD_SEARCH_ACCESS_ID").unwrap_or_default();
    let sec = std::env::var("ICLOUD_SEARCH_ACCESS_SECRET").unwrap_or_default();
    if id.is_empty() || sec.is_empty() {
        bail!(
            "ICLOUD_SEARCH_ACCESS_ID and ICLOUD_SEARCH_ACCESS_SECRET must be set (request from OpenBao secret/sensitive/icloud-search)"
        );
    }
    Ok((id, sec))
}

fn fmt_bytes(b: i64) -> String {
    if b >= 1_000_000_000 {
        format!("{:.2} GB", b as f64 / 1e9)
    } else if b >= 1_000_000 {
        format!("{:.1} MB", b as f64 / 1e6)
    } else if b >= 1_000 {
        format!("{:.1} KB", b as f64 / 1e3)
    } else {
        format!("{b} B")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let base = cli.url.trim_end_matches('/').to_string();

    if let Command::MigrateSqlite {
        sqlite,
        database_url,
        reset,
    } = cli.cmd
    {
        let db = ICloudDb::connect(&database_url, None).await?;
        db.migrate().await?;
        let summary = db.migrate_from_sqlite(&sqlite, reset).await?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    let (cf_id, cf_secret) = require_cf_access_token()?;
    let http = Client::builder()
        .user_agent("icloud-search-cli/0.1")
        .timeout(std::time::Duration::from_secs(60))
        .build()?;

    match cli.cmd {
        Command::Status => {
            let v: Value = http
                .get(format!("{base}/v1/status"))
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Command::File {
            path,
            json: as_json,
        } => {
            let v: Value = http
                .get(format!("{base}/v1/files"))
                .query(&[("path", path)])
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            println!(
                "== {}  [{} · {} · {}]\n",
                v["path"].as_str().unwrap_or("?"),
                v["kind"].as_str().unwrap_or("?"),
                fmt_bytes(v["size"].as_i64().unwrap_or(0)),
                v["mtime"].as_str().unwrap_or(""),
            );
            if let Some(chunks) = v["chunks"].as_array() {
                for ch in chunks {
                    let part = ch["part"].as_str().unwrap_or("");
                    let src = ch["src"].as_str().unwrap_or("?");
                    println!(
                        "--- [{src}{}]",
                        if part.is_empty() {
                            String::new()
                        } else {
                            format!(" · {part}")
                        }
                    );
                    println!("{}\n", ch["text"].as_str().unwrap_or(""));
                }
            }
        }
        Command::Search {
            query,
            limit,
            kind,
            ext,
            under,
            after,
            before,
            mode,
            no_rerank,
            full,
            json: as_json,
        } => {
            let mut qp: Vec<(&str, String)> = vec![
                ("q", query),
                ("limit", limit.to_string()),
                ("mode", mode),
                ("rerank", if no_rerank { "0" } else { "1" }.into()),
                ("full", if full { "1" } else { "0" }.into()),
            ];
            if let Some(v) = kind {
                qp.push(("kind", v));
            }
            if let Some(v) = ext {
                qp.push(("ext", v));
            }
            if let Some(v) = under {
                qp.push(("under", v));
            }
            if let Some(v) = after {
                qp.push(("after", v));
            }
            if let Some(v) = before {
                qp.push(("before", v));
            }

            let v: Value = http
                .get(format!("{base}/v1/search"))
                .query(&qp)
                .header("CF-Access-Client-Id", &cf_id)
                .header("CF-Access-Client-Secret", &cf_secret)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&v)?);
                return Ok(());
            }
            if let Some(hits) = v["hits"].as_array() {
                for h in hits {
                    let via: Vec<&str> = h["via"]
                        .as_array()
                        .map(|a| a.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    println!(
                        "{}  [{} · {} · {}]  score {} via {}",
                        h["path"].as_str().unwrap_or("?"),
                        h["kind"].as_str().unwrap_or("?"),
                        fmt_bytes(h["size"].as_i64().unwrap_or(0)),
                        h["mtime"]
                            .as_str()
                            .unwrap_or("")
                            .chars()
                            .take(10)
                            .collect::<String>(),
                        h["score"].as_f64().unwrap_or(0.0),
                        via.join("+"),
                    );
                    let body = if full {
                        h["text"].as_str().unwrap_or("")
                    } else {
                        h["snippet"].as_str().unwrap_or("")
                    };
                    if !body.is_empty() {
                        for line in body.lines().take(if full { 200 } else { 5 }) {
                            println!("    {line}");
                        }
                    }
                    println!();
                }
            }
            eprintln!(
                "({} candidates, {} ms, reranked={})",
                v["total"].as_u64().unwrap_or(0),
                v["tookMs"].as_u64().unwrap_or(0),
                v["reranked"].as_bool().unwrap_or(false),
            );
        }
        Command::MigrateSqlite { .. } => unreachable!(),
    }

    Ok(())
}
