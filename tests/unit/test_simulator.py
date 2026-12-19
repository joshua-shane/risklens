"""Unit tests for the synthetic transaction simulator and Kaggle loader."""

from __future__ import annotations

from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from ml.data.kaggle import load_kaggle_csv
from ml.data.simulator import (
    FRAUD_PATTERNS,
    MAX_AMOUNT,
    TransactionSimulator,
    generate_dataframe,
)

FIELDS = {
    "txn_id",
    "payer_id",
    "payee_id",
    "amount",
    "timestamp",
    "device_id",
    "geo",
    "channel",
    "merchant_category",
    "is_new_payee",
    "is_fraud",
    "fraud_pattern",
}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return TransactionSimulator(seed=11, fraud_rate=0.02).generate(5_000)


def test_schema_and_ordering(rows: list[dict]) -> None:
    assert all(set(r) >= FIELDS for r in rows)
    ts = [r["timestamp"] for r in rows]
    assert ts == sorted(ts)


def test_fraud_rate_close_to_target(rows: list[dict]) -> None:
    rate = sum(r["is_fraud"] for r in rows) / len(rows)
    assert 0.012 <= rate <= 0.028


def test_all_fraud_patterns_present(rows: list[dict]) -> None:
    patterns = Counter(r["fraud_pattern"] for r in rows if r["is_fraud"])
    assert set(patterns) == set(FRAUD_PATTERNS)


def test_amount_bounds(rows: list[dict]) -> None:
    amounts = np.array([r["amount"] for r in rows])
    assert (amounts > 0).all()
    assert (amounts <= MAX_AMOUNT).all()


def test_timestamps_iso(rows: list[dict]) -> None:
    datetime.fromisoformat(rows[0]["timestamp"].replace("Z", "+00:00"))


def test_velocity_bursts_are_fast(rows: list[dict]) -> None:
    by_payer: dict[str, list[str]] = {}
    for r in rows:
        if r["fraud_pattern"] == "velocity_burst":
            by_payer.setdefault(r["payer_id"], []).append(r["timestamp"])
    assert by_payer, "expected at least one burst"
    big = [t for t in by_payer.values() if len(t) >= 8]
    assert big
    for times in big:
        span = (
            datetime.fromisoformat(max(times).replace("Z", "+00:00"))
            - datetime.fromisoformat(min(times).replace("Z", "+00:00"))
        ).total_seconds()
        assert span <= 70  # sub-5s cadence


def test_mule_ring_shares_payee(rows: list[dict]) -> None:
    mules = [r for r in rows if r["fraud_pattern"] == "mule_ring"]
    assert mules
    assert all(r["payee_id"].startswith("payee_mule_") for r in mules)
    per_payee = pd.DataFrame(mules).groupby("payee_id")["payer_id"].nunique()
    assert (per_payee >= 2).any()


def test_new_device_high_amount(rows: list[dict]) -> None:
    nd = [r for r in rows if r["fraud_pattern"] == "new_device_high_amount"]
    assert nd and all(r["amount"] >= 40_000 for r in nd)


def test_odd_hour_fraud_hours(rows: list[dict]) -> None:
    oh = [r for r in rows if r["fraud_pattern"] == "odd_hour"]
    assert oh
    for r in oh:
        hour = int(r["timestamp"][11:13])
        assert 1 <= hour <= 4


def test_is_new_payee_flag_consistent(rows: list[dict]) -> None:
    seen: dict[str, set[str]] = {}
    for r in rows:
        first = r["payee_id"] not in seen.setdefault(r["payer_id"], set())
        assert r["is_new_payee"] == first or r["is_fraud"]
        seen[r["payer_id"]].add(r["payee_id"])


def test_determinism_same_seed() -> None:
    a = TransactionSimulator(seed=3).generate(200)
    b = TransactionSimulator(seed=3).generate(200)
    assert [r["txn_id"] for r in a] == [r["txn_id"] for r in b]


def test_invalid_fraud_rate_raises() -> None:
    with pytest.raises(ValueError):
        TransactionSimulator(fraud_rate=0.5)


def test_generate_dataframe(rows: list[dict]) -> None:
    df = generate_dataframe(300, seed=5)
    assert set(df.columns) == FIELDS
    assert len(df) == 300


def test_kaggle_loader(tmp_path) -> None:
    cols = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]
    good = pd.DataFrame(np.random.default_rng(0).normal(size=(10, len(cols))), columns=cols)
    p = tmp_path / "creditcard.csv"
    good.to_csv(p, index=False)
    out = load_kaggle_csv(p)
    assert out["source"].eq("kaggle").all() and len(out) == 10

    bad = tmp_path / "bad.csv"
    good.drop(columns=["V3"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required"):
        load_kaggle_csv(bad)
