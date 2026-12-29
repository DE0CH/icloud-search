use super::*;
use icloud_search::query_parse::name_tokens;
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Entry {
    path: String,
    size: i64,
    mod_time: String,
    #[serde(rename = "ID")]
    id: Option<String>,
}

fn kind(ext: &str) -> &'static str {
    match ext {
        "png" | "jpg" | "jpeg" | "webp" | "heic" | "heif" | "avif" | "gif" | "bmp" | "tiff"
        | "tif" | "psd" => "image",
        "arw" | "cr2" | "cr3" | "nef" | "raf" | "orf" | "rw2" | "dng" => "raw",
        "pdf" => "pdf",
        "doc" | "docx" | "xlsx" | "xls" | "ppt" | "pptx" | "odt" | "ods" | "odp" | "rtf" => {
            "office"
        }
        "pages" | "numbers" | "key" => "iwork",
        "mp4" | "mov" | "mkv" | "avi" | "m4v" | "webm" => "video",
        "mp3" | "m4a" | "wav" | "aac" | "flac" | "ogg" => "audio",
        "zip" | "tar" | "gz" | "7z" | "rar" => "archive",
        "txt" | "md" | "html" | "py" | "js" | "ts" | "rs" | "java" | "cpp" | "c" | "h" | "go"
        | "json" | "csv" | "log" | "xml" | "yaml" | "yml" | "tex" | "sql" | "toml" | "tsv"
        | "srt" => "text",
        _ => "other",
    }
}

async fn stage(db: &mut PgConnection, entries: &mut Vec<Value>) -> Result<()> {
    sqlx::query("INSERT INTO listing SELECT * FROM jsonb_to_recordset($1) AS r(path text,fid text,size bigint,mtime text,ext text,kind text,n text,d text) ON CONFLICT DO NOTHING")
 .bind(Json(&*entries)).execute(db).await?;
    entries.clear();
    Ok(())
}

pub async fn run(db: &mut PgConnection) -> Result<()> {
    sqlx::raw_sql("DROP TABLE IF EXISTS pg_temp.listing; CREATE TEMP TABLE listing(path text PRIMARY KEY,fid text,size bigint,mtime text,ext text,kind text,n text,d text)").execute(&mut *db).await?;
    let mut child = rclone()
        .args(["lsjson", "icloud:", "-R", "--files-only", "--no-mimetype"])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut batch = Vec::new();
    let mut end = false;
    while let Some(line) = lines.next_line().await? {
        let line = line.trim();
        if line == "]" {
            end = true;
            break;
        }
        if line == "[" || line.is_empty() {
            continue;
        }
        let e: Entry = serde_json::from_str(line.trim_end_matches(','))?;
        let (n, d) = name_tokens(&e.path);
        let ext = Path::new(&e.path)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        batch.push(json!({"path":e.path,"fid":e.id,"size":e.size,"mtime":e.mod_time,"ext":ext,"kind":kind(&ext),"n":n,"d":d}));
        if batch.len() == 2000 {
            stage(db, &mut batch).await?;
            heartbeat(db, "listing").await?
        }
    }
    ensure!(child.wait().await?.success() && end, "incomplete listing");
    stage(db, &mut batch).await?;
    let mut tx = db.begin().await?;
    let total: i64 = sqlx::query_scalar("SELECT count(*) FROM listing")
        .fetch_one(&mut *tx)
        .await?;
    ensure!(total > 0, "empty listing");
    // Compare instants instead of RFC3339 spellings. Keep existing chunks until replacement succeeds.
    let updated=sqlx::query("UPDATE files f SET size=l.size,mtime=l.mtime,fid=l.fid,ext=l.ext,kind=l.kind,state='new',tries=0,error=NULL,ckey=NULL,note=NULL
 FROM listing l WHERE f.path=l.path AND (f.size<>l.size OR
 CASE WHEN pg_input_is_valid(f.mtime,'timestamptz') AND pg_input_is_valid(l.mtime,'timestamptz')
 THEN f.mtime::timestamptz<>l.mtime::timestamptz ELSE f.mtime IS DISTINCT FROM l.mtime END)").execute(&mut *tx).await?.rows_affected();
    ensure!(updated < 50000, "mass change detected; refusing reindex");
    let added=sqlx::query("INSERT INTO files(path,fid,size,mtime,ext,kind,name_tsv)
 SELECT l.path,l.fid,l.size,l.mtime,l.ext,l.kind,setweight(to_tsvector('simple',l.n),'A')||setweight(to_tsvector('simple',l.d),'B') FROM listing l LEFT JOIN files f USING(path) WHERE f.id IS NULL").execute(&mut *tx).await?.rows_affected();
    ensure!(added < 100000, "unexpected new path count");
    sqlx::query(
        "INSERT INTO kv(k,v) VALUES('last_list',$1) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
    )
    .bind(
        json!({"finished":chrono::Utc::now(),"files":total,"new":added,"changed":updated})
            .to_string(),
    )
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    sqlx::query("DROP TABLE pg_temp.listing")
        .execute(db)
        .await?;
    eprintln!("listing complete: {total}, added {added}, changed {updated}");
    Ok(())
}

#[test]
fn classification() {
    for (ext, want) in [
        ("raf", "raw"),
        ("mov", "video"),
        ("heic", "image"),
        ("unknown", "other"),
        ("", "other"),
        ("key", "iwork"),
    ] {
        assert_eq!(kind(ext), want)
    }
}
