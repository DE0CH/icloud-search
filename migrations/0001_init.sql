CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS files (
    id BIGSERIAL PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    fid TEXT,
    size BIGINT NOT NULL DEFAULT 0,
    mtime TEXT,
    ext TEXT,
    kind TEXT NOT NULL DEFAULT 'other',
    state TEXT NOT NULL DEFAULT 'new',
    prio INT NOT NULL DEFAULT 5,
    tries INT NOT NULL DEFAULT 0,
    error TEXT,
    note TEXT,
    ckey TEXT,
    extracted_at TEXT,
    cost DOUBLE PRECISION NOT NULL DEFAULT 0,
    seen TEXT,
    name_tsv TSVECTOR NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_fid ON files (fid);
CREATE INDEX IF NOT EXISTS idx_files_queue ON files (state, prio, mtime);
CREATE INDEX IF NOT EXISTS idx_files_kind_state ON files (kind, state);
CREATE INDEX IF NOT EXISTS idx_files_name_tsv ON files USING GIN (name_tsv);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    file_id BIGINT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    part TEXT,
    src TEXT NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    tsv TSVECTOR NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks (file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks (content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);

CREATE TABLE IF NOT EXISTS embeddings (
    content_hash TEXT PRIMARY KEY,
    vec HALFVEC(512) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw
    ON embeddings USING hnsw (vec halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS aicache (
    ckey TEXT NOT NULL,
    stage TEXT NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (ckey, stage)
);

CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT
);
