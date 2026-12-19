"""Fraud model training: time-based splits, cost-sensitive XGBoost, SMOTE
comparison, threshold tuning and optional MLflow logging.

Run:
    python -m ml.train --source synthetic --rows 60000 --output models/
    python -m ml.train --source kaggle --csv creditcard.csv --output models/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from ml.data.simulator import TransactionSimulator
from ml.evaluate import classification_metrics, tune_threshold
from ml.features import FEATURE_NAMES, compute_feature_matrix

NEG_LABEL = 0


def build_synthetic_dataset(
    rows: int, seed: int, fraud_rate: float
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate transactions and compute serving-identical features via replay."""
    import fakeredis

    txns = TransactionSimulator(seed=seed, fraud_rate=fraud_rate).generate(rows)
    feats = compute_feature_matrix(txns, fakeredis.FakeStrictRedis())
    X = pd.DataFrame(feats, columns=list(FEATURE_NAMES))
    y = pd.Series(
        [int(t["is_fraud"]) for t in sorted(txns, key=lambda r: r["timestamp"])], name="is_fraud"
    )
    return X, y


def build_kaggle_dataset(csv_path: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the Kaggle credit-card dataset (public, anonymised)."""
    from ml.data.kaggle import V_COLUMNS, load_kaggle_csv

    df = load_kaggle_csv(csv_path)
    cols = [*V_COLUMNS, "Amount"]
    return df[cols], df["Class"].astype(int), cols


def time_split(X: pd.DataFrame, y: pd.Series, fractions: tuple[float, float] = (0.7, 0.15)):
    """Sequential 70/15/15 split preserving temporal order (no shuffle)."""
    n = len(X)
    i1 = int(n * fractions[0])
    i2 = int(n * (fractions[0] + fractions[1]))
    return (X.iloc[:i1], y.iloc[:i1]), (X.iloc[i1:i2], y.iloc[i1:i2]), (X.iloc[i2:], y.iloc[i2:])


def make_xgb(scale_pos: float, seed: int = 7) -> XGBClassifier:
    """Cost-sensitive XGBoost; positive weight compensates class imbalance."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=seed,
        n_jobs=2,
    )


def train_one_variant(
    name: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    use_smote: bool,
    scale_pos: float,
    seed: int,
) -> tuple[XGBClassifier, dict[str, Any]]:
    """Train one model variant (plain cost-sensitive or SMOTE) and tune its threshold."""
    if use_smote:
        from imblearn.over_sampling import SMOTE

        X_fit, y_fit = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)
        scale_pos = 1.0
    else:
        X_fit, y_fit = X_tr, y_tr
    model = make_xgb(scale_pos, seed)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    va_score = model.predict_proba(X_va)[:, 1]
    tuned = tune_threshold(np.asarray(y_va), va_score)
    return model, tuned


def maybe_mlflow(enabled: bool, run_name: str):
    """Start an MLflow run if enabled and importable; returns (mlflow, active)."""
    if not enabled:
        return None, False
    try:
        import mlflow

        mlflow.set_experiment("risklens-fraud")
        mlflow.start_run(run_name=run_name)
        return mlflow, True
    except Exception as exc:  # pragma: no cover - depends on optional install/network
        print(f"mlflow disabled: {exc}")
        return None, False


def train(
    source: str,
    rows: int = 60_000,
    seed: int = 7,
    fraud_rate: float = 0.01,
    csv_path: str | None = None,
    output: str = "models",
    use_mlflow: bool = True,
    smote: bool = True,
) -> dict[str, Any]:
    """Full training pipeline; writes model + metadata and returns summary."""
    if source == "synthetic":
        X, y, feature_names = (
            *build_synthetic_dataset(rows, seed, fraud_rate),
            list(FEATURE_NAMES),
        )
    elif source == "kaggle":
        if not csv_path:
            raise SystemExit("--csv required for kaggle source")
        X, y, feature_names = build_kaggle_dataset(csv_path)
        X, y = X.iloc[:rows], y.iloc[:rows]
    else:
        raise SystemExit(f"unknown source {source}")

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = time_split(X, y)
    pos = int(y_tr.sum()) or 1
    scale_pos = float((len(y_tr) - pos) / pos)

    mlflow_mod, active = maybe_mlflow(use_mlflow, f"{source}-costsensitive")
    model, tuned = train_one_variant(
        "cost_sensitive", X_tr, y_tr, X_va, y_va, False, scale_pos, seed
    )
    test_metrics = classification_metrics(
        np.asarray(y_te), model.predict_proba(X_te)[:, 1], tuned["threshold"]
    )

    summary: dict[str, Any] = {
        "source": source,
        "rows": len(X),
        "feature_names": feature_names,
        "scale_pos_weight": scale_pos,
        "thresholds": {"block": tuned["threshold"], "review": round(tuned["threshold"] * 0.5, 4)},
        "constraint_met": tuned["constraint_met"],
        "val": {
            k: tuned[k] for k in ("precision", "recall", "f1", "pr_auc", "false_positive_rate")
        },
        "test": {
            k: test_metrics[k]
            for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "false_positive_rate")
        },
        "test_confusion": test_metrics["confusion"],
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if smote and source == "synthetic":
        sm, sm_tuned = train_one_variant("smote", X_tr, y_tr, X_va, y_va, True, scale_pos, seed)
        sm_te = classification_metrics(
            np.asarray(y_te), sm.predict_proba(X_te)[:, 1], sm_tuned["threshold"]
        )
        summary["smote_test"] = {
            k: sm_te[k] for k in ("precision", "recall", "f1", "pr_auc", "false_positive_rate")
        }

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(out_dir / "xgb_fraud.json")
    (out_dir / "metadata.json").write_text(json.dumps(summary, indent=2))

    if active and mlflow_mod is not None:  # pragma: no cover - optional integration
        try:
            mlflow_mod.log_params(
                {
                    "source": source,
                    "rows": len(X),
                    "scale_pos_weight": scale_pos,
                    "block_threshold": summary["thresholds"]["block"],
                }
            )
            for split in ("val", "test"):
                for k, v in summary[split].items():
                    if isinstance(v, (int, float)):
                        mlflow_mod.log_metric(f"{split}_{k}", v)
            mlflow_mod.log_artifact(str(out_dir / "metadata.json"))
        finally:
            mlflow_mod.end_run()
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["synthetic", "kaggle"], default="synthetic")
    ap.add_argument("--rows", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fraud-rate", type=float, default=0.01)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--output", default="models")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-smote", action="store_true")
    a = ap.parse_args(argv)
    s = train(
        a.source, a.rows, a.seed, a.fraud_rate, a.csv, a.output, not a.no_mlflow, not a.no_smote
    )
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
