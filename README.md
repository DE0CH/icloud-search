# icloud-search

Standalone hybrid filename + content + semantic search over Deyao's iCloud Drive (`https://icloud.deyaochen.com`).

- **Architecture:** Stateless Rust HTTP server + Web UI + CLI backed by CNPG PostgreSQL 18 + `pgvector` (`halfvec(512)` HNSW) and GIN `tsvector` with CJK character spacing.
- **Security:** Protected strictly at the **Cloudflare Access** edge (Deyao's email for `/` Web UI, approval-gated Service Token in OpenBao `secret/sensitive/icloud-search` for `/v1/*` API). Zero `DELETE` endpoints; `NetworkPolicy` admits ingress only from `cloudflared`.
- **Deployment:** GitOps via `DE0CH/homelab-2` (`apps/icloud-search/` + `sealed/icloud-search/`).

## Live indexing

Run the separate `icloud-indexer` binary with a writable, bounded /tmp volume.
It uses DATABASE_URL, ICLOUD_RCLONE_CONF (an [icloud] remote), RCLONE_CONFIG
(a writable path), INDEXER_OPENROUTER_API (dedicated USD 50 lifetime key)
and AI_BUDGET_USD=75 (lifetime vision limit, including migrated spend).
Do not give the worker the query server's inference key.

The worker lists recursively 12 hours after the last successful scan. New and
changed files are queued. Absent paths are retained, so deleted files and old
names can still appear. A failed scan never replaces the snapshot. The worker
also drains the existing queue during listing. Images and RAW previews use
Qwen Omni Flash. Document text is extracted locally via LibreOffice and Poppler,
with OCR for low-text pages among the first 150. Archives index member names.
Unsupported files use names only. Audio and video processing is disabled.
Inputs over 512 MiB and text output over 16 MiB are bounded. Inspect errors
and requeue after resolving format or size issues.

The PostgreSQL session lock serializes paid calls. Reservations count toward
spend if no cost response arrives. The provider key caps all calls including
embeddings. Source chunks are swapped transactionally and pending embeddings
survive restarts. No existing vector backfill runs. Check /v1/status for
worker and scan timestamps, lastList, byState and indexerSpentUsd.
If Apple trust expires, refresh the remote, reseal the worker secret and
replace the worker pod to pick up its new session.

## Progress dashboard

Open `/progress` behind the same Cloudflare Access policy as search.
The dashboard refreshes every 30 seconds while visible and reads only grouped
counts, worker timestamps and spending from `/v1/progress`. Each server caches
the snapshot for 20 seconds. The time chart counts the most recent extraction
per file, excluding filename-only updates. Completion excludes skipped files.
The budget labels reflect the deployed USD 50 key and USD 75 vision limits.
