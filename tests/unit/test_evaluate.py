"""Metric and threshold-tuning tests on synthetic scores."""

from __future__ import annotations

import numpy as np

from ml.evaluate import classification_metrics, tune_threshold


def _scores() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(1000, dtype=int), np.ones(50, dtype=int)]
    s = np.r_[rng.uniform(0, 0.3, 1000), rng.uniform(0.6, 1.0, 50)]
    return y, s


def test_metrics_perfect_separation() -> None:
    y, s = _scores()
    m = classification_metrics(y, s, 0.5)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert m["false_positive_rate"] == 0.0
    assert m["pr_auc"] > 0.99
    assert m["confusion"] == {"tn": 1000, "fp": 0, "fn": 0, "tp": 50}


def test_metrics_mid_threshold_counts() -> None:
    y, s = _scores()
    m = classification_metrics(y, s, 0.8)
    assert m["confusion"]["fn"] > 0 and m["confusion"]["tn"] > 1000 - 50


def test_tune_threshold_meets_constraints() -> None:
    y, s = _scores()
    t = tune_threshold(y, s, target_recall=0.95, max_fpr=0.01)
    assert t["constraint_met"] is True
    assert 0.5 < t["threshold"] < 0.9
    assert t["recall"] >= 0.95 and t["false_positive_rate"] <= 0.01


def test_pattern_breakdown() -> None:
    from ml.evaluate import pattern_breakdown

    patterns = [None, None, "velocity_burst", "velocity_burst", "mule_ring", "odd_hour"]
    y = np.array([0, 0, 1, 1, 1, 1])
    y_hat = np.array([0, 0, 1, 0, 1, 0])
    b = pattern_breakdown(patterns, y, y_hat)
    assert b["velocity_burst"] == {"count": 2.0, "recall": 0.5, "share_of_fraud": 0.5}
    assert b["mule_ring"]["recall"] == 1.0
    assert b["odd_hour"]["recall"] == 0.0
    assert pattern_breakdown([None, None], np.array([0, 0]), np.array([0, 0])) == {}


def test_tune_threshold_infeasible_falls_back_to_f1() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.9, 0.8, 0.1, 0.2])  # inverted ranking: constraints impossible
    t = tune_threshold(y, s, target_recall=1.0, max_fpr=0.0)
    assert t["constraint_met"] is False
    assert "threshold" in t and "f1" in t
