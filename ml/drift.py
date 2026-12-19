"""Population Stability Index drift monitoring for serving features.

PSI buckets the baseline distribution (deciles) and compares it with the
current window. Convention: PSI < 0.1 stable, 0.1-0.2 moderate, > 0.2 alert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_ALERT = 0.2


def psi(
    expected: np.ndarray | list[float], actual: np.ndarray | list[float], bins: int = 10
) -> float:
    """PSI between two samples of one feature (0.0 for identical distributions)."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp, act = exp[np.isfinite(exp)], act[np.isfinite(act)]
    if exp.size == 0 or act.size == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:  # constant baseline
        return 0.0 if np.allclose(act, exp[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    e_cnt = np.histogram(exp, bins=edges)[0].clip(1)
    a_cnt = np.histogram(act, bins=edges)[0].clip(1)
    e_pct, a_pct = e_cnt / e_cnt.sum(), a_cnt / a_cnt.sum()
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def drift_report(
    baseline: pd.DataFrame, current: pd.DataFrame, features: list[str] | None = None
) -> pd.DataFrame:
    """Per-feature PSI table sorted by severity, with an `alert` column."""
    cols = features or [c for c in baseline.columns if c in current.columns]
    rows = []
    for c in cols:
        value = psi(baseline[c].to_numpy(), current[c].to_numpy())
        rows.append({"feature": c, "psi": value, "alert": value > PSI_ALERT})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def any_alert(report: pd.DataFrame) -> bool:
    """True when at least one feature breaches the 0.2 PSI threshold."""
    return bool(report["alert"].any()) if len(report) else False
