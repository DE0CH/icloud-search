mod ai;
mod extract;
mod scan;

use ai::Ai;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sqlx::{Connection, PgConnection, types::Json};
use std::{env, path::Path, process::Stdio, time::Duration};
use tokio::{process::Command, time::sleep};

fn rclone() -> Command {
    let mut c = Command::new("rclone");
    c.env_clear()
        .env("HOME", "/tmp")
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .arg("--config")
        .arg(env::var("RCLONE_CONFIG").unwrap_or_default())
        .args([
            "--log-level",
            "ERROR",
            "--contimeout",
            "20s",
            "--timeout",
            "90s",
        ])
        .kill_on_drop(true)
        .stderr(Stdio::null());
    c
}

async fn heartbeat(db: &mut PgConnection, state: &str) -> Result<()> {
    let k = if state.starts_with("list") {
        "index_scan"
    } else {
        "index_worker"
    };
    sqlx::query("INSERT INTO kv(k,v) VALUES($1,json_build_object('at',now(),'state',$2::text)::text) ON CONFLICT(k) DO UPDATE SET v=excluded.v")
 .bind(k).bind(state).execute(db).await?;
    Ok(())
}

async fn listing(url: String) -> Result<()> {
    let mut db = PgConnection::connect(&url).await?;
    sqlx::query("SELECT pg_advisory_lock(4851282)")
        .execute(&mut db)
        .await?;
    loop {
        let due:bool=sqlx::query_scalar("SELECT COALESCE((SELECT (v::jsonb->>'finished')::timestamptz < now()-interval '12 hours' FROM kv WHERE k='last_list'),true)").fetch_one(&mut db).await?;
        let request: Option<String> =
            sqlx::query_scalar("SELECT v FROM kv WHERE k='relist_requested_at' AND v IS NOT NULL")
                .fetch_optional(&mut db)
                .await?;
        if due || request.is_some() {
            heartbeat(&mut db, "listing").await?;
            let ok = matches!(
                tokio::time::timeout(Duration::from_secs(43200), scan::run(&mut db)).await,
                Ok(Ok(()))
            );
            heartbeat(&mut db, if ok { "list-complete" } else { "list-failed" }).await?;
            if ok {
                sqlx::query("DELETE FROM kv WHERE k='relist_requested_at' AND v=$1")
                    .bind(request)
                    .execute(&mut db)
                    .await?;
            } else {
                eprintln!("listing failed; snapshot retained");
                sleep(Duration::from_secs(870)).await;
            }
        }
        sleep(Duration::from_secs(30)).await;
    }
}

async fn vectors(db: &mut PgConnection, ai: &Ai) -> Result<()> {
    let hashes: Vec<String> =
        sqlx::query_scalar("SELECT content_hash FROM index_pending ORDER BY content_hash LIMIT 16")
            .fetch_all(&mut *db)
            .await?;
    if hashes.is_empty() {
        return Ok(());
    }
    let items=sqlx::query_as::<_,(String,String)>("SELECT DISTINCT ON (c.content_hash) c.content_hash,c.text FROM chunks c LEFT JOIN embeddings e USING(content_hash) WHERE c.content_hash=ANY($1) AND e.content_hash IS NULL").bind(&hashes).fetch_all(&mut *db).await?;
    if !items.is_empty() {
        ai.embed(db, &items).await?
    }
    sqlx::query("DELETE FROM index_pending WHERE content_hash=ANY($1)")
        .bind(hashes)
        .execute(db)
        .await?;
    Ok(())
}

async fn work(db: &mut PgConnection, ai: &Ai) -> Result<()> {
    // The queue contains only newly produced chunks, never a backfill of the snapshot.
    sqlx::raw_sql("CREATE TABLE IF NOT EXISTS index_pending(content_hash text PRIMARY KEY);
 INSERT INTO kv(k,v) VALUES('indexer_spent','0'),('ai_spent','0'),('embed_spent','0') ON CONFLICT DO NOTHING;
 UPDATE files SET state='new',tries=0 WHERE state='error' AND kind IN ('image','raw','office','pdf','iwork','text','archive') AND error IS DISTINCT FROM 'indexer extraction failed'").execute(&mut *db).await?;
    let mut failures = 0;
    loop {
        heartbeat(db, "running").await?;
        // Consume each retry request atomically, including requests made while offline.
        sqlx::query(
            "WITH requested AS (DELETE FROM kv WHERE k='retry_requested_at' RETURNING k)
            UPDATE files SET state='new',tries=0,error=NULL
            WHERE state='error' AND EXISTS (SELECT FROM requested)",
        )
        .execute(&mut *db)
        .await?;
        sqlx::raw_sql("UPDATE files SET state='done',error=NULL,tries=0,note='Filename only',extracted_at=now()::text WHERE state IN ('error','new','wait-ai') AND kind='other';
 UPDATE files SET state='skipped',note='Audio and video AI disabled',error=NULL WHERE state IN ('error','new','wait-ai') AND kind IN ('audio','video')").execute(&mut *db).await?;
        let rows:Vec<(i64,String,String,i64,Option<String>)>=sqlx::query_as("SELECT id,path,kind,size,mtime FROM files WHERE state IN ('new','wait-ai') AND kind IN ('image','raw','office','pdf','iwork','text','archive') ORDER BY tries,prio,mtime DESC LIMIT 64").fetch_all(&mut *db).await?;
        if rows.is_empty() {
            vectors(db, ai).await?;
            heartbeat(db, "idle").await?;
            sleep(Duration::from_secs(30)).await;
        }
        for (id, path, kind, size, mtime) in rows {
            heartbeat(db, "extracting").await?;
            match extract::file(db, ai, id, &path, &kind, size, mtime.as_deref()).await {
                Ok(()) => {
                    failures = 0;
                    vectors(db, ai).await?
                }
                Err(e) if e.is::<ai::Budget>() => return Err(e),
                Err(_) => {
                    failures += 1;
                    sqlx::query("UPDATE files SET tries=tries+1,state=CASE WHEN tries>=2 THEN 'error' ELSE state END,error='indexer extraction failed' WHERE id=$1 AND size=$2 AND mtime IS NOT DISTINCT FROM $3").bind(id).bind(size).bind(mtime).execute(&mut *db).await?;
                    if failures >= 5 {
                        heartbeat(db, "backoff").await?;
                        sleep(Duration::from_secs(300)).await;
                        failures = 0;
                    }
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let url = env::var("DATABASE_URL")?;
    let mut db = PgConnection::connect(&url).await?;
    sqlx::query("SELECT pg_advisory_lock(4851281)")
        .execute(&mut db)
        .await?;
    let key = env::var("INDEXER_OPENROUTER_API")?;
    let cap: f64 = env::var("AI_BUDGET_USD")?.parse()?;
    ensure!(
        cap > 0. && cap <= 75. && !key.is_empty(),
        "invalid budget or key"
    );
    let ai = Ai {
        http: reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?,
        key,
        cap,
    };
    let config = env::var("RCLONE_CONFIG")?;
    if !Path::new(&config).exists() {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&config)?
            .write_all(env::var("ICLOUD_RCLONE_CONF")?.as_bytes())?;
    }
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
    r=listing(url)=>r,
    r=work(&mut db,&ai)=>{
    if r.as_ref().is_err_and(|e|e.is::<ai::Budget>()){
    heartbeat(&mut db,"budget-paused").await?;
    sleep(Duration::from_secs(3600)).await;
    return Ok(())
    }
    r
    },
    _=term.recv()=>Ok(())
    }
}
