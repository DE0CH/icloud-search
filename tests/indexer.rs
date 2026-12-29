//! Local smoke test. Requires rclone on PATH and an empty disposable pgvector database.
//! INDEX_TEST_DATABASE_URL=... cargo test --test indexer -- --ignored
use anyhow::Result;
use sqlx::{Connection, PgConnection};
use std::{fs, path::Path, time::Duration};
use tokio::{
    process::Command,
    time::{sleep, timeout},
};

async fn run_until(
    url: &str,
    config: &Path,
    db: &mut PgConnection,
    condition: &'static str,
) -> Result<()> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_icloud-indexer"))
        .env_clear()
        .env("DATABASE_URL", url)
        .env("AI_BUDGET_USD", "75")
        .env("INDEXER_OPENROUTER_API", "offline-test")
        .env("RCLONE_CONFIG", config)
        .kill_on_drop(true)
        .spawn()?;
    timeout(Duration::from_secs(10), async {
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("worker exited {status}")
            }
            if sqlx::query_scalar::<_, bool>(condition)
                .fetch_one(&mut *db)
                .await?
            {
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    child.kill().await?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires an empty disposable PostgreSQL database"]
async fn list_restart_and_reuse_cache() -> Result<()> {
    let url = std::env::var("INDEX_TEST_DATABASE_URL")?;
    let mut db = PgConnection::connect(&url).await?;
    let empty: bool =
        sqlx::query_scalar("SELECT to_regclass('files') IS NULL AND to_regclass('kv') IS NULL")
            .fetch_one(&mut db)
            .await?;
    anyhow::ensure!(empty, "refusing to use an existing index");
    sqlx::raw_sql(include_str!("../migrations/0001_init.sql"))
        .execute(&mut db)
        .await?;
    let tmp = tempfile::tempdir()?;
    let files = tmp.path().join("files");
    fs::create_dir(&files)?;
    let conf = tmp.path().join("rclone.conf");
    fs::write(
        &conf,
        format!("[icloud]\ntype = alias\nremote = {}\n", files.display()),
    )?;
    for name in ["other.unknown", "video.mov", "一.txt", "two.txt"] {
        fs::write(files.join(name), "cached")?;
    }
    // Duplicate files should use one pre-existing embedding without contacting the provider.
    sqlx::query("INSERT INTO embeddings VALUES (encode(sha256('cached'::bytea),'hex'),array_fill(1.0::real, ARRAY[512])::halfvec)").execute(&mut db).await?;
    run_until(
        &url,
        &conf,
        &mut db,
        "SELECT EXISTS(SELECT 1 FROM kv WHERE k='last_list')",
    )
    .await?;
    sqlx::query("UPDATE files SET state='error',error='other' WHERE kind='other'")
        .execute(&mut db)
        .await?;
    run_until(&url,&conf,&mut db,"SELECT count(*) FILTER(WHERE state='done')=3 AND count(*) FILTER(WHERE state='skipped')=1 FROM files").await?;
    let result:(i64,i64,i64,String)=sqlx::query_as("SELECT (SELECT count(*) FROM chunks),(SELECT count(*) FROM embeddings),(SELECT count(*) FROM index_pending),v FROM kv WHERE k='indexer_spent'").fetch_one(&mut db).await?;
    assert_eq!(result, (2, 1, 0, "0".into()));
    let progress: serde_json::Value = sqlx::query_scalar(include_str!("../src/progress.sql"))
        .fetch_one(&mut db)
        .await?;
    assert_eq!(progress["history"]["0"], 2); // filename-only updates excluded
    assert_eq!(progress["pendingVectors"], 0);
    assert_eq!(progress["groups"].as_array().unwrap().len(), 3);
    Ok(())
}
