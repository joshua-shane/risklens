# RiskLens

Explainable, real-time UPI fraud & risk scoring. Scores each payment in
**< 100 ms (p95)**, returns **APPROVE / REVIEW / BLOCK**, explains every
decision with **SHAP**, and records it in a **tamper-evident Merkle audit log**.

> All transaction data is synthetic (or the public Kaggle credit-card set).
> No real PII is used or handled.

## Quick start (3 commands)

```bash
cp .env.example .env          # 1. configure (defaults work for dev)
make install && make train    # 2. python deps + train the model
make up                       # 3. docker compose: api, worker, dashboard, pg, redis, mlflow
```

Then:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/v1/score \
  -H "X-API-Key: dev-key-change-me" -H "Content-Type: application/json" \
  -d '{"txn_id":"t1","payer_id":"p1","payee_id":"q1","amount":45000,
       "timestamp":1770000000,"device_id":"d9","geo":"del","channel":"P2P",
       "is_new_payee":true}'
open http://localhost:8501    # analyst dashboard
```

Without Docker: `make train && make score` (SQLite + fakeredis dev fallbacks).

## Architecture

See [docs/architecture.md](docs/architecture.md) (full diagrams + sequence) and
[docs/model_card.md](docs/model_card.md), [docs/threat_model.md](docs/threat_model.md).

```mermaid
sequenceDiagram
  participant C as Client
  participant A as /v1/score
  participant F as Redis FeatureStore
  participant M as Rules + XGBoost + SHAP
  participant D as Postgres (decisions + Merkle audit)
  C->>A: txn (+API key, idempotency key)
  A->>F: rolling counts, z-score, indegree
  A->>M: hard rules, then score + top-5 reasons
  A->>D: decision + audit leaf (+ checkpoint every N)
  A-->>C: APPROVE/REVIEW/BLOCK + reasons (<100ms p95)
```

## Repository layout

| Path | Purpose |
|---|---|
| `services/api/` | FastAPI decision service (auth, rate limit, idempotency, metrics) |
| `services/worker/` | Redis Streams consumer running the same pipeline |
| `services/simulator/` | Synthetic UPI generator → CSV/stdout/stream |
| `services/dashboard/` | Streamlit analyst console |
| `ml/` | features, training, evaluation, SHAP, drift, retraining |
| `audit/` | Merkle tree, append-only log, verifier CLI |
| `infra/` | Dockerfiles, compose, Alembic migrations |
| `tests/` | unit / integration / Locust load tests |

## Results

**Model quality** — 60,000 synthetic UPI transactions, ~1% fraud, time-based
70/15/15 split, threshold tuned on validation to recall ≥ 90% at FPR ≤ 1%
(constraint met). Test split:

| Variant | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| XGBoost + `scale_pos_weight` (serving model) | 0.802 | 0.904 | 0.850 | 0.925 | 0.993 | 0.24% |
| XGBoost + SMOTE | 0.956 | 0.915 | 0.935 | 0.973 | — | 0.04% |
| Rules engine (hard blocks) | — | — | — | — | — | catches 100% of over-cap & velocity violations pre-model |

Test confusion (serving model): TP 85 / FP 21 / FN 9 / TN 8885.

**Latency** — Locust against one API worker on a laptop (SQLite WAL + fakeredis
in dev mode; production topology is Postgres + shared Redis + N replicas):

| Concurrency | Throughput (achieved) | Client p50 | Client p95 | Server-side scoring p95 |
|---|---|---|---|---|
| 10 users | 89 req/s | 28 ms | 470 ms* | ≤ 25 ms |
| 25 users | 150 req/s | 75 ms | 340 ms* | ≤ 25 ms |
| 50 users | 143 req/s | 260 ms | 660 ms* | ≤ 25 ms |

\* client percentiles include request queueing once offered load exceeds the
single worker's capacity. The `/metrics` Prometheus histogram
`risklens_decision_latency_ms` over 6,954 decisions: **96% ≤ 25 ms, 98.6% ≤ 100 ms**
for the full feature→rules→model→SHAP path. At ~150 TPS per API worker,
the 1,000 TPS target requires ~7–8 replicas fronting Postgres + Redis (the
Docker Compose scales with `docker compose up --scale api=8`).

**Audit** — every decision is a Merkle leaf; checkpoints every N decisions;
`python -m audit.verify` exits non-zero on payload edits, hash forgeries, and
row deletions (covered by tests).

**Quality** — 100+ unit/integration tests, coverage **>80%** enforced in CI
(`--cov` gate), ruff + mypy clean.

## Development

```bash
make test     # ruff + mypy + pytest (coverage gate: 80%)
make load     # locust headless run against localhost:8000
make up / make down
```

Verify the audit log after any incident:

```bash
python -m audit.verify --database-url $DATABASE_URL
```

## Stretch features

- **Mule-ring graph features** (`ml/graph.py`, NetworkX): payee fan-in degree and
  shared-device components over a sliding window. Enable via feature flag
  `RISKLENS_GRAPH=true`.
- **LLM case narrative** (flag `RISKLENS_LLM_REPORT=true`): drafts a
  suspicious-activity report from the stored SHAP reasons — never used for the
  decision itself.

## Limitations

- Synthetic data: learned separations are demo-quality; thresholds and features
  must be recalibrated on real traffic before any production use.
- Laptop benchmarks: absolute throughput is host-bound; the design scales
  horizontally (stateless API/worker + Redis + Postgres).
- SQLite multi-process mode (dev only) serializes writes; Postgres is required
  for the multi-replica path.
- MLflow is optional at train time (guarded import) and the dashboard is a
  single-user demo UI (no SSO/RBAC yet).
- SHAP explanations are correlational, not causal; adverse-action policies need
  human review (the dashboard workflow assumes this).

## License

MIT — see [LICENSE](LICENSE).
