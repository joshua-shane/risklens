# RiskLens architecture

```mermaid
flowchart LR
  subgraph ingest
    SIM[simulator\nsynthetic UPI feed] -->|XADD risklens:txns| RS[(Redis Streams)]
  end
  subgraph serving
    RS --> W[worker\nfeature compute + score]
    UP[upstream switch /\nPOST /v1/score] --> API[FastAPI decision service]
    API --> P[ScoringPipeline]
    W --> P
    P --> FS[(Redis feature store\nrl:* keys, TTLs)]
    P --> XGB[XGBoost + rules engine]
    P --> SHP[SHAP top-5 reasons]
  end
  subgraph record
    P --> PG[(PostgreSQL\ndecisions / audit_log / checkpoints / analyst_actions)]
    PG --> VER[audit verifier CLI\nmerkle root checks]
  end
  subgraph analysts
    PG --> DASH[Streamlit dashboard]
    DASH -->|confirm fraud / false positive| PG
    PG --> RETRAIN[ml/retrain.py feedback loop]
    RETRAIN --> MF[(MLflow experiments)]
  end
```

## Scoring sequence

```mermaid
sequenceDiagram
  participant C as Client / Worker
  participant A as FastAPI /v1/score
  participant F as FeatureStore (Redis)
  participant R as Rules engine
  participant M as XGBoost
  participant S as SHAP explainer
  participant D as Postgres (decisions + audit)

  C->>A: POST txn (+ X-API-Key, Idempotency-Key)
  A->>A: auth + rate limit + pydantic validation
  A->>D: idempotency lookup (replay if hit)
  A->>F: compute(txn) — rolling counts, z-score, indegree
  A->>R: apply_rules (cap / blacklist / velocity)
  alt hard block
    R-->>A: BLOCK + reason (model skipped)
  else scored
    A->>M: predict_proba(features)
    A->>S: top-5 SHAP reasons -> plain language
  end
  A->>D: INSERT decision + Merkle leaf, checkpoint every N
  A-->>C: 200 {decision, score, reasons, latency_ms} (<100 ms p95)
```

## Data flow in production

1. `simulator` publishes transactions to the `risklens:txns` Redis stream.
2. `worker` consumes with a consumer group (at-least-once) and runs the shared
   `ScoringPipeline` — identical code to the API path.
3. `api` serves synchronous `POST /v1/score` for upstream callers that need an
   inline decision.
4. Every decision is a leaf of an append-only Merkle tree; periodic checkpoints
   store roots. `python -m audit.verify` detects edits and deletions.
5. The dashboard reads decisions, exposes the alert queue, SHAP reasons,
   analyst actions, KPIs and a PSI drift panel.
6. Analyst labels feed `ml/retrain.py`; experiments are tracked in MLflow.

## Latency design notes

- Features are O(log n) Redis ZSET ops (6 reads/writes per txn), not scans.
- Hard rules short-circuit before the model; blocks on the cap never pay for
  inference.
- SHAP runs on one row against a ≤300-tree ensemble (single-digit ms).
- Decision + audit leaf are written in one DB transaction.
