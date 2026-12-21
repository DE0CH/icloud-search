# icloud-search

Standalone hybrid filename + content + semantic search over Deyao's iCloud Drive (`https://icloud.deyaochen.com`).

- **Architecture:** Stateless Rust HTTP server + Web UI + CLI backed by CNPG PostgreSQL 18 + `pgvector` (`halfvec(512)` HNSW) and GIN `tsvector` with CJK character spacing.
- **Security:** Protected strictly at the **Cloudflare Access** edge (Deyao's email for `/` Web UI, approval-gated Service Token in OpenBao `secret/sensitive/icloud-search` for `/v1/*` API). Zero `DELETE` endpoints; `NetworkPolicy` admits ingress only from `cloudflared`.
- **Deployment:** GitOps via `DE0CH/homelab-2` (`apps/icloud-search/` + `sealed/icloud-search/`).
