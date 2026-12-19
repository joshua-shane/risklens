"""End-to-end training pipeline test on a small synthetic dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> tuple[Path, dict]:
    from ml.train import train

    out = tmp_path_factory.mktemp("models")
    summary = train(
        source="synthetic",
        rows=4_000,
        seed=13,
        fraud_rate=0.03,
        output=str(out),
        use_mlflow=False,
        smote=False,
    )
    return out, summary


def test_artifacts_written(trained: tuple[Path, dict]) -> None:
    out, _ = trained
    assert (out / "xgb_fraud.json").exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["feature_names"] and meta["thresholds"]["block"] > meta["thresholds"]["review"]


def test_model_predicts(trained: tuple[Path, dict]) -> None:
    out, summary = trained
    import numpy as np
    from xgboost import XGBClassifier

    from ml.features import FEATURE_NAMES

    clf = XGBClassifier()
    clf.load_model(str(out / "xgb_fraud.json"))
    x = np.zeros((3, len(FEATURE_NAMES)))
    probs = clf.predict_proba(x)[:, 1]
    assert probs.shape == (3,)
    assert 0.0 <= float(probs.max()) <= 1.0
    assert summary["test"]["recall"] > 0.3  # fraud patterns are learnable


def test_metrics_reported(trained: tuple[Path, dict]) -> None:
    _, summary = trained
    for key in ("precision", "recall", "f1", "pr_auc", "false_positive_rate"):
        assert key in summary["test"]
    assert summary["test"]["false_positive_rate"] < 0.2


def test_kaggle_source_validation(tmp_path: Path) -> None:
    import pandas as pd

    from ml.train import build_kaggle_dataset

    cols = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(1.0, index=range(5), columns=cols)
    df["Class"] = 0
    p = tmp_path / "cc.csv"
    df.to_csv(p, index=False)
    X, y, names = build_kaggle_dataset(str(p))
    assert len(X) == 5 and names[-1] == "Amount" and int(y.sum()) == 0
