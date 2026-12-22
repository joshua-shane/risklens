"""Binary-classification metrics for imbalanced fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Precision/recall/F1/PR-AUC/ROC-AUC/false-positive rate at a threshold."""
    y_hat = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def tune_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_recall: float = 0.90,
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Pick the highest threshold with recall >= target and FPR <= cap.

    Falls back to the best-F1 threshold when the constraints are jointly
    infeasible, reporting which happened.
    """
    cands = np.unique(np.concatenate([[0.0, 1.0], y_score]))
    best: dict[str, Any] | None = None
    fallback: dict[str, Any] | None = None
    for thr in cands:
        m = classification_metrics(y_true, y_score, float(thr))
        if m["f1"] > (fallback or {}).get("f1", -1.0):
            fallback = {"threshold": float(thr), **m}
        if (
            m["recall"] >= target_recall
            and m["false_positive_rate"] <= max_fpr
            and (best is None or thr > best["threshold"])
        ):
            best = {"threshold": float(thr), **m}
    if best is not None:
        return {"constraint_met": True, **best}
    assert fallback is not None
    return {"constraint_met": False, **fallback}


def pattern_breakdown(
    patterns: list[str | None], y_true: np.ndarray, y_hat: np.ndarray
) -> dict[str, dict[str, float]]:
    """Recall and share per fraud pattern among labelled-fraud rows.

    `patterns` is the simulator's fraud_pattern column aligned to y_true;
    legitimate rows carry None.
    """
    out: dict[str, dict[str, float]] = {}
    total_fraud = int(np.sum(y_true)) or 1
    for name in sorted({p for p in patterns if p}):
        mask = np.array([p == name for p in patterns]) & (np.asarray(y_true) == 1)
        caught = int(np.sum(mask & (np.asarray(y_hat) == 1)))
        count = int(np.sum(mask))
        out[name] = {
            "count": float(count),
            "recall": caught / count if count else 0.0,
            "share_of_fraud": count / total_fraud,
        }
    return out


def save_plots(
    y_true: np.ndarray, y_score: np.ndarray, out_dir: str, prefix: str = "val"
) -> list[str]:
    """Render PR curve + score histogram PNGs; returns written paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    paths: list[str] = []
    p, r, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots()
    ax.plot(r, p, label=f"PR-AUC={ap:.3f}")
    ax.set(xlabel="recall", ylabel="precision", title=f"{prefix} PR curve")
    ax.legend()
    fp = f"{out_dir}/{prefix}_pr_curve.png"
    fig.savefig(fp, bbox_inches="tight")
    plt.close(fig)
    paths.append(fp)

    fig, ax = plt.subplots()
    ax.hist(y_score[y_true == 0], bins=50, alpha=0.6, label="legit", density=True)
    ax.hist(y_score[y_true == 1], bins=50, alpha=0.6, label="fraud", density=True)
    ax.set(yscale="log", title=f"{prefix} score distribution")
    ax.legend()
    fp2 = f"{out_dir}/{prefix}_score_hist.png"
    fig.savefig(fp2, bbox_inches="tight")
    plt.close(fig)
    paths.append(fp2)
    return paths
