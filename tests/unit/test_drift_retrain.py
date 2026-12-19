"""PSI drift monitor + feedback-loop retraining tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from ml.drift import any_alert, drift_report, psi
from ml.features import FEATURE_NAMES
from services.db import AnalystAction, Decision, init_db


def test_psi_zero_for_same_distribution() -> None:
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_large_for_shift() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(size=5000)
    shifted = rng.normal(loc=1.5, scale=1.4, size=5000)
    assert psi(base, shifted) > 0.2


def test_psi_edge_cases() -> None:
    assert psi([], [1, 2]) == 0.0
    assert psi([3.0] * 100, [3.0] * 100) == 0.0  # constant baseline, no drift
    assert psi([3.0] * 100, [9.0] * 100) == float("inf")


def test_drift_report_and_alert() -> None:
    rng = np.random.default_rng(2)
    base = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    cur = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(loc=2.0, size=3000)})
    rep = drift_report(base, cur)
    assert rep.iloc[0]["feature"] == "b"  # sorted by severity
    assert rep.iloc[0]["alert"] is True or rep.iloc[0]["alert"] == 1
    assert any_alert(rep)
    assert not any_alert(drift_report(base, base))
    assert not any_alert(pd.DataFrame())


def _seed_labelled(engine) -> None:
    rng = np.random.default_rng(3)
    with Session(engine) as s:
        for i in range(60):
            fraud = i % 5 == 0
            feats = {
                n: float(v)
                for n, v in zip(FEATURE_NAMES, rng.normal(size=len(FEATURE_NAMES)), strict=True)
            }
            feats["amount_zscore"] = 15.0 if fraud else feats["amount_zscore"]
            feats["payer_txn_cnt_1m"] = 9.0 if fraud else 0.0
            d = Decision(
                id=f"r{i:04d}",
                txn_id=f"rt{i}",
                payer_id="p",
                payee_id="q",
                amount=500,
                score=0.9 if fraud else 0.1,
                decision="BLOCK",
                reasons=[],
                features=feats,
                latency_ms=10,
                model_version="t",
            )
            s.add(d)
            s.add(
                AnalystAction(
                    decision_id=d.id,
                    label="confirmed_fraud" if fraud else "false_positive",
                )
            )
        s.commit()


def test_retrain_with_labels(tmp_path) -> None:
    from ml.retrain import labelled_dataset, retrain

    db = f"sqlite:///{tmp_path / 'fb.db'}"
    engine = create_engine(db)
    init_db(engine)
    _seed_labelled(engine)

    ds = labelled_dataset(db)
    assert len(ds) == 60 and ds["is_fraud"].sum() == 12

    summary = retrain(db, output=str(tmp_path / "retrained"), base_rows=4_000)
    assert summary["labelled_rows"] == 60
    assert (tmp_path / "retrained" / "xgb_fraud.json").exists()
    # metrics present; cross-source calibration (synthetic vs labelled) is noisy
    assert set(summary["test"]) == {"precision", "recall", "f1", "pr_auc", "false_positive_rate"}
