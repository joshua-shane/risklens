# Changelog

All notable changes to RiskLens. Format loosely follows Keep a Changelog;
versions are milestone-based.

## [Unreleased] — 2026-12-22

### Added

- `GET /v1/decisions` — recent-decision list endpoint with `limit` and
  `decision` filters (auth + rate limit applied like all v1 routes).
- `X-Request-Id` correlation middleware: echoes caller-supplied ids or mints
  one per request, returned on every response.
- `ml.evaluate.pattern_breakdown` — per-fraud-pattern recall and share, so
  regressions can be attributed to velocity/mule/device/odd-hour cohorts.
- `.dockerignore` for lean, reproducible image build contexts.
- Contributor docs: operations runbook, changelog, contributing guide.

### Fixed

- Declared `prometheus-client` in project dependencies (CI caught it).

## [0.1.0] — 2026-12-19

Initial production-style monorepo.

### Added

- **Simulator** — synthetic UPI transaction generator with four injected fraud
  patterns (velocity bursts, new-device high-amount, mule rings, odd-hour
  transfers), ~1% labelled fraud; optional Kaggle credit-card source.
- **Feature store** — Redis-backed rolling counts (1m/5m/1h), amount z-score,
  new-payee, device/geo change, payee in-degree; identical code path for
  training and serving (no train/serve skew).
- **Model** — rules engine + cost-sensitive XGBoost, SMOTE comparison,
  time-based splits, threshold tuning to recall ≥ 90% at FPR ≤ 1%, MLflow
  tracking (optional). Test: F1 0.850 / PR-AUC 0.925.
- **Explainability** — SHAP top-5 reasons per decision as plain-language
  strings (native TreeSHAP fast path, shap-package parity tested).
- **Decision API** — FastAPI `POST /v1/score`, `GET /v1/decisions/{id}`,
  `GET /v1/audit/proof/{id}`, `/health`, `/metrics`; API-key auth, token-bucket
  rate limiting, idempotency keys, structured JSON logging.
- **Worker** — Redis Streams consumer group running the shared pipeline.
- **Audit log** — append-only Merkle tree with cumulative checkpoints,
  inclusion-proof endpoint, and a CLI verifier that detects payload edits,
  hash forgeries and row deletions.
- **Dashboard** — Streamlit alert queue, SHAP case detail, analyst actions as
  labels, KPI panel, PSI drift monitor (> 0.2 alerts).
- **Feedback loop** — `ml/retrain.py` retrains on analyst labels.
- **Stretch** — NetworkX mule-ring graph features; flag-gated LLM SAR
  narrative with deterministic offline fallback.
- **Quality** — 101 tests, 91% coverage (80% gate), ruff + mypy clean, GitHub
  Actions CI incl. live Postgres/Redis integration and docker builds.

### Fixed

- Declared `prometheus-client` in project dependencies (CI caught the missing
  import on clean installs).
