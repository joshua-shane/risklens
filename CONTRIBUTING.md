# Contributing to RiskLens

Thanks for your interest! Small, focused PRs are easiest to review.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install          # pip install -e ".[ml,dev,load,dashboard,db]"
make train            # trains models/ (required before the API/worker tests)
make test             # ruff + mypy + pytest with the 80% coverage gate
```

No Docker needed for unit tests (SQLite + fakeredis dev fallbacks).
`make up` runs the full stack; the CI integration job mirrors it with live
Postgres/Redis services.

## Conventions

- **Commits** — Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`,
  `perf:`, `chore:`), one logical change per commit.
- **Style** — ruff (line length 100) + `ruff format`; mypy must stay clean for
  `services/`, `ml/`, `audit/`. Type hints and docstrings on public functions.
- **Tests** — every feature ships with unit tests under `tests/unit/` or the
  service's `tests/` folder; anything needing live services goes in
  `tests/integration/` with the `integration` marker.
- **Feature changes** — if you touch `ml/features.py`, re-run `make train` and
  the API tests together: training and serving must stay bit-identical.
- **Thresholds** — never hardcode decision cutoffs; they come from
  `models/metadata.json` produced by threshold tuning.

## Adding a fraud pattern or feature

1. Extend `ml/data/simulator.py` and add simulator tests proving the pattern
   is detectable (timestamps, group sizes, labels).
2. Add the feature to `ml/features.py` + `FEATURE_NAMES` and write FeatureStore
   tests against fakeredis (cold start, window expiry, TTLs).
3. Retrain and record the new metrics in `CHANGELOG.md` and the README results
   table.

## Reporting issues

Include: Python version, which services are running, the failing command, and
full traceback. For latency claims, attach `GET /metrics` output.

By contributing, you agree your contributions are licensed under MIT.
