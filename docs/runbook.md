# Operations runbook

Day-to-day procedures for running RiskLens. Commands assume the Docker Compose
stack (`make up`) unless noted.

## Health & metrics

```bash
curl -s localhost:8000/health                      # liveness
curl -s localhost:8000/metrics | grep decision_latency   # latency histogram
```

- **p95 > 100 ms sustained** → check worker/API CPU, Redis latency
  (`redis-cli --latency`), and Postgres slow queries. Model + SHAP is < 10 ms;
  tails are almost always infra.
- **Rising `risklens_rejections_total`** → a caller is hammering rate limits;
  verify it is the expected upstream, then adjust `RATE_LIMIT_RPS` per key.

## Audit integrity check (run daily and after any incident)

```bash
python -m audit.verify --database-url "$DATABASE_URL"
```

Exit `0` = intact. Exit `1` prints issues:

| Issue kind | Meaning | First response |
|---|---|---|
| `payload_edit` | Row rewritten in place | Freeze DB write creds, diff payload vs `decisions` table |
| `root_mismatch` | Tree disagrees with checkpoint (forgery/reorder) | Compare against off-box checkpoint export |
| `gap` / `deleted_rows` | Rows removed | Restore from replica/WAL, then investigate access logs |

Export checkpoint roots to WORM storage weekly; they are the external witness.

## Retraining (drift or feedback-driven)

1. Dashboard shows a red PSI panel when any feature exceeds 0.2 → capture the
   baseline CSV path shown in the panel.
2. `python -m ml.retrain --output models_retrained/` (uses analyst labels).
3. Compare metrics + thresholds in `models_retrained/metadata.json` against
   production; promote only if recall ≥ target at FPR ≤ 1%.
4. Swap `MODEL_PATH`, restart API and worker, watch the latency histogram and
   block rate for 24 h.

Rollback = point `MODEL_PATH`/`METADATA_PATH` back and restart.

## Incident: bad model decision batch

1. Stop scoring traffic at the upstream (fail-open to REVIEW is the switch
   default — confirm with payments).
2. `SELECT id FROM decisions WHERE created_at > '…' AND decision = '…'` to
   scope; analyst labels correct the feedback loop.
3. Hard rules (`MAX_AMOUNT`, `VELOCITY_BLOCK_1M`, blacklists) still protect
   the obvious cases while the model is out.

## Key env vars

`DATABASE_URL`, `REDIS_URL`, `MODEL_PATH`, `METADATA_PATH`, `API_KEYS`,
`RATE_LIMIT_RPS/_BURST`, `MAX_AMOUNT`, `VELOCITY_BLOCK_1M`,
`CHECKPOINT_EVERY`, `AUDIT_ENABLED`, `USE_FAKEREDIS` (must be false in prod).

## Scaling

Stateless API/worker → `docker compose up --scale api=8 --scale worker=4`.
Redis feature state is shared; Postgres is the only coordinated writer.
