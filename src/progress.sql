-- One pass over files. Only parse recent worker timestamps, never the entire migrated snapshot.
-- Exclude filename-only updates from throughput. Age bucket 0 is the newest two minutes.
WITH grouped AS (
    SELECT kind, state, count(*) AS files, sum(size)::bigint AS bytes,
        CASE WHEN state='done' AND kind <> 'other'
              AND extracted_at >= to_char(now() - interval '2 days','YYYY-MM-DD')
              AND pg_input_is_valid(extracted_at, 'timestamptz')
             THEN floor(extract(epoch FROM now() - extracted_at::timestamptz) / 120)::int
        END AS age
    FROM files
    GROUP BY kind, state, age
), totals AS (
    SELECT kind, state, sum(files) AS files, sum(bytes) AS bytes
    FROM grouped GROUP BY kind, state
), history AS (
    SELECT age, sum(files) AS files FROM grouped
    WHERE age BETWEEN 0 AND 719 GROUP BY age
)
SELECT jsonb_build_object(
    'at', now(),
    'groups', COALESCE((SELECT jsonb_agg(to_jsonb(t)) FROM totals t),'[]'::jsonb),
    'history', COALESCE((SELECT jsonb_object_agg(age,files) FROM history),'{}'::jsonb),
    'worker', (SELECT v::jsonb FROM kv WHERE k='index_worker'),
    'scan', (SELECT v::jsonb FROM kv WHERE k='index_scan'),
    'lastList', (SELECT v::jsonb FROM kv WHERE k='last_list'),
    'spent', (SELECT v::numeric FROM kv WHERE k='indexer_spent'),
    'vision', (SELECT v::numeric FROM kv WHERE k='ai_spent'),
    'pendingVectors', (SELECT count(*) FROM index_pending)
)
