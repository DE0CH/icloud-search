use super::*;
use icloud_search::query_parse::{cjk_space, pg_clean};
use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;

pub fn hash(buf: &[u8]) -> String {
    format!("{:x}", Sha256::digest(buf))
}
pub fn chunks(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let n = rest.char_indices().nth(1600).map_or(rest.len(), |(i, _)| i);
        let (s, r) = rest.split_at(n);
        result.push(s.to_owned());
        rest = r.trim_start();
    }
    result
}

async fn run(dir: &Path, cmd: &str, args: &[&str]) -> Result<Vec<u8>> {
    let mut child = Command::new(cmd)
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("HOME", dir)
        .env("TMPDIR", dir)
        .current_dir(dir)
        .args(args)
        .kill_on_drop(true)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut out = Vec::new();
    tokio::time::timeout(Duration::from_secs(100), async {
        child
            .stdout
            .take()
            .unwrap()
            .take(16_777_217)
            .read_to_end(&mut out)
            .await?;
        ensure!(
            out.len() <= 16_777_216 && child.wait().await?.success(),
            "extractor failed"
        );
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    Ok(out)
}

async fn cached(db: &mut PgConnection, key: &str, stage: &str) -> Result<Option<String>> {
    Ok(
        sqlx::query_scalar("SELECT result FROM aicache WHERE ckey=$1 AND stage=$2")
            .bind(key)
            .bind(stage)
            .fetch_optional(db)
            .await?,
    )
}

async fn photo(db: &mut PgConnection, ai: &Ai, dir: &Path, key: &str, raw: bool) -> Result<String> {
    if let Some(text) = cached(db, key, "vision").await? {
        return Ok(text);
    }
    let mut source = "input[0]";
    if raw {
        for field in ["-JpgFromRaw", "-PreviewImage", "-ThumbnailImage"] {
            if let Ok(bytes) = run(dir, "exiftool", &["-b", field, "input"]).await
                && bytes.starts_with(&[255, 216])
            {
                std::fs::write(dir.join("preview.jpg"), bytes)?;
                source = "preview.jpg";
                break;
            }
        }
    }
    let jpeg = run(
        dir,
        "convert",
        &[
            source,
            "-auto-orient",
            "-thumbnail",
            "1600x1600>",
            "-quality",
            "85",
            "jpeg:-",
        ],
    )
    .await?;
    ensure!(jpeg.starts_with(&[255, 216]), "invalid photo");
    ai.vision(db, key, jpeg, "vision").await
}

type Part = (String, &'static str, String);
async fn document(
    db: &mut PgConnection,
    ai: &Ai,
    dir: &Path,
    key: &str,
    ext: &str,
) -> Result<Vec<Part>> {
    if ext != "pdf" {
        let filename = format!("input.{ext}");
        std::fs::rename(dir.join("input"), dir.join(&filename))?;
        run(
            dir,
            "libreoffice",
            &[
                &format!("-env:UserInstallation=file://{}/profile", dir.display()),
                "--headless",
                "--convert-to",
                "pdf",
                &filename,
            ],
        )
        .await?;
    } else {
        std::fs::rename(dir.join("input"), dir.join("input.pdf"))?
    }
    let bytes = run(dir, "pdftotext", &["-layout", "input.pdf", "-"]).await?;
    let text = String::from_utf8_lossy(&bytes);
    let mut parts = Vec::new();
    for (i, page) in text.split_terminator('\x0c').enumerate() {
        let number = (i + 1).to_string();
        if page.trim().chars().count() >= 20 || i >= 150 {
            parts.push((number, "text", page.to_owned()));
            continue;
        }
        let stage = format!("ocr:{number}");
        let body = if let Some(s) = cached(db, key, &stage).await? {
            s
        } else {
            let jpeg = run(
                dir,
                "pdftoppm",
                &[
                    "-f",
                    &number,
                    "-l",
                    &number,
                    "-scale-to",
                    "1600",
                    "-singlefile",
                    "-jpeg",
                    "input.pdf",
                ],
            )
            .await?;
            ensure!(jpeg.starts_with(&[255, 216]), "bad pdf page");
            ai.vision(db, key, jpeg, &stage).await?
        };
        parts.push((number, "ocr", body));
        heartbeat(db, "extracting").await?;
    }
    ensure!(!parts.is_empty(), "no pages");
    Ok(parts)
}

pub async fn file(
    db: &mut PgConnection,
    ai: &Ai,
    id: i64,
    path: &str,
    kind: &str,
    size: i64,
    mtime: Option<&str>,
) -> Result<()> {
    ensure!((0..=536870912).contains(&size), "size limit");
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let dest = dir.join("input");
    let status = tokio::time::timeout(
        Duration::from_secs(300),
        rclone()
            .args([
                "copyto",
                "--retries",
                "1",
                "--max-transfer",
                "536870913",
                &format!("icloud:{path}"),
            ])
            .arg(&dest)
            .status(),
    )
    .await??;
    ensure!(
        status.success() && dest.metadata()?.len() == size as u64,
        "download failed or file changed"
    );
    let key = {
        let mut digest = Sha256::new();
        std::io::copy(&mut std::fs::File::open(&dest)?, &mut digest)?;
        format!("{:x}", digest.finalize())
    };
    let ext = Path::new(path)
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let parts = match kind {
        "image" | "raw" => vec![(
            "1".into(),
            "vision",
            photo(db, ai, dir, &key, kind == "raw").await?,
        )],
        "pdf" | "office" | "iwork" => {
            ensure!(
                !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()),
                "extension"
            );
            document(db, ai, dir, &key, &ext).await?
        }
        "text" => {
            ensure!(size <= 16777216, "text limit");
            vec![("1".into(), "text", std::fs::read_to_string(dest)?)]
        }
        "archive" => vec![(
            "1".into(),
            "members",
            String::from_utf8_lossy(&run(dir, "bsdtar", &["-tf", "input"]).await?).into_owned(),
        )],
        _ => anyhow::bail!("unsupported kind"),
    };
    let mut tx = db.begin().await?;
    if sqlx::query_scalar::<_, i64>(
        "SELECT id FROM files WHERE id=$1 AND size=$2 AND mtime IS NOT DISTINCT FROM $3 FOR UPDATE",
    )
    .bind(id)
    .bind(size)
    .bind(mtime)
    .fetch_optional(&mut *tx)
    .await?
    .is_none()
    {
        return Ok(());
    }
    sqlx::query("DELETE FROM chunks WHERE file_id=$1")
        .bind(id)
        .execute(&mut *tx)
        .await?;
    for (part, src, body) in parts {
        for s in chunks(&pg_clean(&body)) {
            let h = hash(s.as_bytes());
            sqlx::query("INSERT INTO chunks(file_id,part,src,text,content_hash,tsv) VALUES($1,$2,$3,$4,$5,to_tsvector('simple',$6))").bind(id).bind(&part).bind(src).bind(&s).bind(&h).bind(cjk_space(&s)).execute(&mut *tx).await?;
            sqlx::query("INSERT INTO index_pending(content_hash) SELECT $1 WHERE NOT EXISTS(SELECT 1 FROM embeddings WHERE content_hash=$1) ON CONFLICT DO NOTHING").bind(h).execute(&mut *tx).await?;
        }
    }
    sqlx::query("UPDATE files SET state='done',ckey=$2,tries=0,error=NULL,note=NULL,extracted_at=now()::text WHERE id=$1").bind(id).bind(key).execute(&mut *tx).await?;
    tx.commit().await?;
    Ok(())
}

#[test]
fn unicode_chunks() {
    let s = "中🚀".repeat(1601);
    assert_eq!(chunks(&s).len(), 3);
    assert_eq!(chunks(&s).concat(), s);
}
