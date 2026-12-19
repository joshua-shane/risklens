"""Rules engine and decision threshold tests."""

from __future__ import annotations

from typing import Any

import pytest

from ml.decide import RuleConfig, Thresholds, apply_rules, classify

TXN: dict[str, Any] = {
    "txn_id": "t",
    "payer_id": "p",
    "payee_id": "q",
    "amount": 500.0,
    "device_id": "d",
    "timestamp": "2026-02-01T10:00:00Z",
}
FEATS: dict[str, float] = {"payer_txn_cnt_1m": 2.0}
CFG = RuleConfig(
    blacklist_payees=frozenset({"bad_payee"}), blacklist_devices=frozenset({"bad_dev"})
)


def test_normal_txn_no_rule() -> None:
    assert apply_rules(TXN, FEATS, CFG) is None


def test_amount_over_cap_blocks() -> None:
    out = apply_rules({**TXN, "amount": 150_000.0}, FEATS, CFG)
    assert out is not None and out[0] == "BLOCK"
    assert "exceeds hard cap" in out[1]


def test_blacklisted_payee_blocks() -> None:
    out = apply_rules({**TXN, "payee_id": "bad_payee"}, FEATS, CFG)
    assert out is not None and "blacklisted" in out[1]


def test_blacklisted_device_blocks() -> None:
    out = apply_rules({**TXN, "device_id": "bad_dev"}, FEATS, CFG)
    assert out is not None and "Device" in out[1]


def test_velocity_block() -> None:
    out = apply_rules(TXN, {"payer_txn_cnt_1m": 20.0}, CFG)
    assert out is not None and "Velocity" in out[1]
    assert apply_rules(TXN, {"payer_txn_cnt_1m": 14.0}, CFG) is None


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.9, "BLOCK"),
        (0.85, "BLOCK"),
        (0.5, "REVIEW"),
        (0.4, "REVIEW"),
        (0.39, "APPROVE"),
        (0.0, "APPROVE"),
    ],
)
def test_classify(score: float, expected: str) -> None:
    assert classify(score, Thresholds(review=0.40, block=0.85)) == expected
