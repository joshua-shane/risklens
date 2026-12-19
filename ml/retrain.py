"""Feedback loop: retrain the fraud model using analyst labels.

Analyst-confirmed cases (services.db.AnalystAction) are merged with a synthetic
base dataset — decisions store their exact serving features, so labelled rows
re-enter training without any feature recomputation (no skew).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from ml.evaluate import classification_metrics
from ml.features import FEATURE_NAMES
from ml.train import build_synthetic_dataset, time_split
from services.db import AnalystAction, Decision, engine_from_url

LABEL_TO_Y = {"confirmed_fraud": 1, "false_positive": 0}


def labelled_dataset(database_url: str) -> pd.DataFrame:
    """One row per labelled decision: stored features + analyst label."""
    engine = engine_from_url(database_url)
    with Session(engine) as s:
        rows = s.execute(
            select(Decision.features, AnalystAction.label).join(
                AnalystAction, AnalystAction.decision_id == Decision.id
            )
        ).all()
    records = []
    for feats, label in rows:
        if feats and label in LABEL_TO_Y:
            rec = dict(feats)
            rec["is_fraud"] = LABEL_TO_Y[label]
            records.append(rec)
    return pd.DataFrame(records)


def retrain(
    database_url: str,
    output: str = "models_retrained",
    base_rows: int = 20_000,
    seed: int = 7,
    weight_labelled: int = 3,
) -> dict[str, Any]:
    """Merge labelled feedback with synthetic base data, retrain, save artifacts."""
    labelled = labelled_dataset(database_url)
    X_base, y_base = build_synthetic_dataset(base_rows, seed, 0.02)
    frames = [X_base]
    labels = [y_base.to_numpy()]
    if len(labelled):
        cols = list(FEATURE_NAMES)
        frames.append(labelled[cols])
        labels.append(labelled["is_fraud"].to_numpy())
    X = pd.concat(frames, ignore_index=True)
    y = pd.Series(np.concatenate(labels))
    w = np.ones(len(X))
    w[len(X_base) :] = weight_labelled  # analyst feedback counts more than synthetic base rows

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = time_split(X, y)
    pos = int(y_tr.sum()) or 1
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=float((len(y_tr) - pos) / pos),
        eval_metric="aucpr",
        early_stopping_rounds=20,
        tree_method="hist",
        random_state=seed,
        n_jobs=2,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], sample_weight=w[: len(X_tr)], verbose=False)
    thr = (
        json.loads(Path("models/metadata.json").read_text())["thresholds"]
        if Path("models/metadata.json").exists()
        else {"block": 0.5, "review": 0.25}
    )
    metrics = classification_metrics(
        np.asarray(y_te), model.predict_proba(X_te)[:, 1], thr["block"]
    )

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(out / "xgb_fraud.json")
    summary = {
        "retrained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "labelled_rows": int(len(labelled)),
        "weight_labelled": weight_labelled,
        "thresholds": thr,
        "feature_names": list(FEATURE_NAMES),
        "test": {
            k: metrics[k] for k in ("precision", "recall", "f1", "pr_auc", "false_positive_rate")
        },
    }
    (out / "metadata.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--database-url", default=None)
    ap.add_argument("--output", default="models_retrained")
    ap.add_argument("--base-rows", type=int, default=20_000)
    args = ap.parse_args(argv)
    import os

    url = args.database_url or os.environ.get("DATABASE_URL", "sqlite:///risklens.db")
    print(json.dumps(retrain(url, args.output, args.base_rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
