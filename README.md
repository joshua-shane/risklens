<img src="assets/header.svg" width="100%" alt="risklens by Joshua Shane — Cybersecurity x Fintech"/>

<div align="center">

# 🛡️ RiskLens

**Explainable, real-time UPI fraud & risk scoring**

Score every payment in **< 100 ms (p95)** · **APPROVE / REVIEW / BLOCK** ·
**SHAP-explained decisions** · **tamper-evident Merkle audit log**

![CI](https://img.shields.io/badge/tests-101%20passing-brightgreen?logo=pytest)
![Coverage](https://img.shields.io/badge/coverage-91%25-green?logo=codecov)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Latency](https://img.shields.io/badge/p95_scoring-25_ms-orange)

> **Research/demo project.** All transaction data is synthetic (or the public
> Kaggle credit-card set). No real PII is used, stored, or handled.

</div>

---

## Contents

- [Why RiskLens](#why-risklens)
- [Key capabilities](#key-capabilities)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Scoring flow](#scoring-flow)
- [API reference](#api-reference)
- [Results](#results)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Development & quality gates](#development--quality-gates)
- [Stretch features](#stretch-features)
- [Limitations & responsible use](#limitations--responsible-use)
- [Documentation](#documentation)
- [License](#license)

## Why RiskLens

Fraud teams face a triple bind: decisions must be **fast**, regulators demand
**explanations**, and litigators require **evidence that the record wasn't
altered**. Most open-source stacks solve one of the three. RiskLens solves all
three in one service:

1. **Speed** — streaming Redis feature store + a 300-tree XGBoost ensemble +
   native TreeSHAP, p95 ≤ 25 ms server-side.
2. **Explainability** — every decision carries top-5 SHAP reasons translated
   into plain language ("Amount is 8x higher than this user's average").
3. **Integrity** — each decision is a leaf of an append-only Merkle tree with
   periodic checkpointed roots; a verifier CLI proves the log has not been
   edited — or that it has.

## Key capabilities

| Area | What you get |
|---|---|
| **Simulator** | Realistic synthetic UPI traffic with 4 injected fraud patterns: velocity bursts, new-device high-amount, mule rings, odd-hour transfers (~1% labelled) |
| **Feature store** | Per-user rolling counts (1m/5m/1h), amount z-score, new-payee, device/geo change, payee in-degree — **identical code offline and online** (no train/serve skew) |
| **Decision engine** | Hard rules (amount cap, blacklists, velocity) short-circuit before a cost-sensitive XGBoost score; threshold tuned to recall ≥ 90% at FPR ≤ 1% |
| **Explanations** | SHAP top-5 reasons per decision → analyst-readable strings |
| **Decision API** | FastAPI, Pydantic validation, API-key auth, token-bucket rate limiting, idempotency keys, structured JSON logs, Prometheus metrics |
| **Stream worker** | Redis Streams consumer group (at-least-once) sharing the exact scoring pipeline |
| **Audit trail** | Merkle tree, inclusion-proof endpoint, CLI verifier — detects edits **and deletions** |
| **Dashboard** | Streamlit: alert queue by risk, SHAP case detail, analyst actions as labels, KPI panel, PSI drift monitor (> 0.2 alerts) |
| **Feedback loop** | `ml/retrain.py` retrains on analyst labels; MLflow experiment tracking |
| **Ops** | Docker Compose stack, Alembic migrations, GitHub Actions CI (lint, type, tests, coverage gate, docker build, live integration) |

## Quick start

### With Docker (full stack)

```bash
git clone <your-fork>/risklens.git && cd risklens
cp .env.example .env
make install && make train     # python deps + model training (~2 min CPU)
make up                        # api :8000 · worker · dashboard :8501 · postgres · redis · mlflow :5000
```

### Without Docker (dev fallbacks: SQLite + fakeredis)

```bash
make install && make train && make score
```

### Try a decision

```bash
curl -s -X POST http://localhost:8000/v1/score \
  -H "X-API-Key: dev-key-change-me" -H "Content-Type: application/json" -d '{
    "txn_id": "demo1", "payer_id": "payer_00042", "payee_id": "payee_0007",
    "amount": 45000, "timestamp": "2026-05-01T03:12:00Z",
    "device_id": "dev_new", "geo": "del", "channel": "P2P", "is_new_payee": true
  }' | python -m json.tool
```

```json
{
  "decision": "BLOCK",
  "score": 0.972,
  "reasons": [
    {"feature": "amount_zscore", "impact": 1.83, "text": "Amount is 12x higher than this user's typical spend"},
    {"feature": "is_night",      "impact": 0.61, "text": "Transfer during odd hours (00:00-05:00)"}
  ],
  "latency_ms": 9.4
}
```

Open **http://localhost:8501** for the analyst dashboard.

## Architecture

```mermaid
flowchart LR
  SIM[simulator<br/>synthetic UPI feed] -->|XADD| RS[(Redis Streams)]
  RS --> W[stream worker]
  UP[upstream switch<br/>POST /v1/score] --> API[FastAPI decision service]
  W --> P[ScoringPipeline]
  API --> P
  P --> FS[(Redis feature store<br/>rl: keys with TTLs)]
  P --> XGB[rules engine + XGBoost]
  P --> SHP[TreeSHAP reasons]
  P --> PG[(PostgreSQL<br/>decisions · audit leaves · checkpoints · labels)]
  PG --> VER[audit verifier CLI]
  PG --> DASH[Streamlit console]
  DASH -->|analyst labels| PG
  PG --> RETRAIN[retraining loop] --> MF[(MLflow)]
```

Full diagrams and design notes: [docs/architecture.md](docs/architecture.md).

## Scoring flow

```mermaid
sequenceDiagram
  participant C as Client / Worker
  participant A as POST /v1/score
  participant F as FeatureStore (Redis)
  participant R as Rules → XGBoost → SHAP
  participant D as Postgres (decision + Merkle leaf)

  C->>A: txn (+X-API-Key, optional Idempotency-Key)
  A->>A: auth · rate limit · pydantic validation
  A->>D: idempotency replay lookup
  A->>F: rolling counts, z-score, in-degree
  A->>R: hard rules (or score + top-5 reasons)
  A->>D: decision + audit leaf (+ periodic checkpoint)
  A-->>C: APPROVE / REVIEW / BLOCK + reasons (< 100 ms p95)
```

## API reference

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `POST` | `/v1/score` | ✅ | Score a payment; honours `Idempotency-Key`; returns decision, score, SHAP reasons, latency |
| `GET` | `/v1/decisions` | ✅ | Recent decisions; `limit` + `decision=APPROVE\|REVIEW\|BLOCK` filters |
| `GET` | `/v1/decisions/{id}` | ✅ | Full decision record (features, reasons, model version) |
| `GET` | `/v1/audit/proof/{id}` | ✅ | Merkle inclusion proof for the decision |
| `GET` | `/health` | — | Liveness |
| `GET` | `/metrics` | — | Prometheus text format (latency histogram, decision counters) |

Errors: `401` invalid key · `422` schema violation · `429` rate limited · `404` unknown id.

## Results

### Model (60,000 synthetic txns · ~1% fraud · time-ordered split)

| Variant | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| **XGBoost + `scale_pos_weight`** (serving) | 0.802 | 0.904 | 0.850 | 0.925 | 0.993 | 0.24% |
| XGBoost + SMOTE | 0.956 | 0.915 | 0.935 | 0.973 | — | 0.04% |

Confusion matrix (serving model, test split): TP 85 · FP 21 · FN 9 · TN 8,885.
Hard rules independently catch 100% of over-cap and velocity-cap violations
before the model runs.

### Latency (Locust, 6,954 decisions, laptop, 1 API worker)

| Concurrency | Throughput | Client p50 | Server-side p95 |
|---|---|---|---|
| 10 users | 89 req/s | 28 ms | ≤ 25 ms |
| 25 users | 150 req/s | 75 ms | ≤ 25 ms |
| 50 users | 143 req/s | 260 ms | ≤ 25 ms |

The Prometheus histogram shows **96% of decisions ≤ 25 ms** and **98.6% ≤ 100 ms**
end-to-end through features + rules + model + SHAP. At ~150 TPS per worker,
the 1,000 TPS target is met by scaling: `docker compose up --scale api=8`
against Postgres + shared Redis. Client-side tails under offered-load
saturation are queueing on the single laptop worker, reported as measured.

## Project layout

```
risklens/
├── services/
│   ├── api/          # FastAPI app: routes, auth, rate limit, metrics, schemas
│   ├── worker/       # Redis Streams consumer (shared pipeline)
│   ├── simulator/    # synthetic transaction generator CLI
│   └── dashboard/    # Streamlit console + query layer + SAR narrative
├── ml/
│   ├── data/         # simulator + Kaggle loader
│   ├── features.py   # THE feature pipeline (offline == online)
│   ├── train.py      # splits, cost-sensitive XGB, SMOTE, threshold tuning, MLflow
│   ├── evaluate.py   # metrics, PR plots
│   ├── explain.py    # SHAP → plain-language reasons
│   ├── drift.py      # PSI monitor
│   ├── graph.py      # (stretch) mule-ring graph features
│   └── retrain.py    # analyst-feedback retraining
├── audit/            # merkle.py · log.py · verify.py (library + CLI)
├── infra/            # docker-compose, Dockerfiles, alembic/
├── tests/            # unit · integration (live stack) · load/locustfile.py
└── docs/             # architecture · model card · threat model
```

## Configuration

Everything is environment-driven — see [.env.example](.env.example).
Key settings: `DATABASE_URL`, `REDIS_URL`, `API_KEYS`, `RATE_LIMIT_RPS`,
`MAX_AMOUNT`, `VELOCITY_BLOCK_1M`, `CHECKPOINT_EVERY`, `MODEL_PATH`.
Secrets are never committed.

## Development & quality gates

```bash
make test     # ruff + mypy + pytest (coverage gate: 80%)
make train    # retrain + MLflow run
make load     # Locust sweep against localhost:8000
make up       # full stack (Docker)  /  make down
python -m audit.verify --database-url $DATABASE_URL   # prove log integrity
```

CI (GitHub Actions) runs: lint → type-check → unit tests + coverage gate →
train smoke → docker build → integration tests against live Postgres/Redis
(including `alembic upgrade head`).

## Stretch features

- **Mule-ring detection** — `ml/graph.py`: NetworkX window graph; payee fan-in
  score + shared-device sybil clusters.
- **LLM case narrative** — `services/dashboard/narrative.py` behind
  `RISKLENS_LLM_REPORT=true`: any OpenAI-compatible endpoint via `LLM_API_BASE`,
  deterministic template fallback offline. Advisory text only — never part of
  the decision.

## Limitations & responsible use

- Trained on synthetic data — recalibrate thresholds and features before any
  real deployment; the Kaggle source is for experimentation only.
- SHAP explains correlation, not causation; humans decide on flagged cases.
- Audit integrity is *tamper-evident*, not tamper-*proof*: export checkpoint
  roots to WORM storage for stronger guarantees.
- No real PII by design; on real data, run fairness audits (new-user payee
  flags disproportionately affect legitimately new customers).

## Documentation

- [Architecture](docs/architecture.md) — components, sequence diagrams, latency design
- [Model card](docs/model_card.md) — inputs, performance, intended use, governance
- [Threat model](docs/threat_model.md) — trust boundaries and mitigations

## License

MIT — see [LICENSE](LICENSE).
