"""SHAP-based explanations converted into plain-language fraud reasons.

Primary path uses the shap package (TreeExplainer). If shap is unavailable we
fall back to XGBoost's built-in TreeSHAP contributions (pred_contribs), which
are mathematically identical for tree models.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

TOP_K = 5


@dataclass(frozen=True)
class Reason:
    """One ranked explanation item for a decision."""

    feature: str
    value: float
    impact: float  # SHAP value (log-odds contribution)
    text: str  # plain-language sentence


def humanize(feature: str, value: float) -> str:
    """Template a plain-language sentence for a feature value."""
    if feature == "amount_zscore":
        ratio = max(value, 0.0) + 1.0
        return f"Amount is {ratio:.0f}x higher than this user's typical spend"
    if feature == "amount_log":
        amount = math.expm1(value)
        return f"High transaction amount ({amount:,.0f})"
    if feature == "payer_txn_cnt_1m":
        return f"{int(value)} payments by this user in the last minute (velocity burst)"
    if feature == "payer_txn_cnt_5m":
        return f"{int(value)} payments in the last 5 minutes"
    if feature == "payer_txn_cnt_1h":
        return f"{int(value)} payments in the last hour"
    if feature == "is_new_payee":
        return "First-ever payment to this payee"
    if feature == "device_changed":
        return "Device changed from this user's last transaction"
    if feature == "geo_changed":
        return "Location changed from this user's last transaction"
    if feature == "payee_payer_cnt_1h":
        return f"Payee received from {int(value)} distinct payers in the last hour (possible mule)"
    if feature == "is_night":
        return "Transfer during odd hours (00:00-05:00)"
    if feature == "hour":
        return f"Transaction at hour {int(value)} of day"
    if feature == "channel_idx":
        return f"Channel index {int(value)}"
    return f"{feature} = {value:.2f}"


class Explainer:
    """Loads a saved XGBoost model and produces top-k SHAP reasons per decision."""

    def __init__(self, model_path: str | Path, feature_names: list[str]) -> None:
        from xgboost import Booster

        self.feature_names = list(feature_names)
        self.booster = Booster()
        self.booster.load_model(str(model_path))
        self._explainer: Any = None
        try:
            import shap

            self._explainer = shap.TreeExplainer(self.booster)
        except Exception:  # pragma: no cover - depends on optional install
            self._explainer = None

    def contributions(self, feats: dict[str, float]) -> np.ndarray:
        """Per-feature SHAP values (log-odds), last column is the base value."""
        x = np.array([[float(feats.get(n, 0.0)) for n in self.feature_names]])
        if self._explainer is not None:
            out = np.asarray(self._explainer.shap_values(x))
            return out.reshape(-1)
        from xgboost import DMatrix

        margin = self.booster.predict(
            DMatrix(x, feature_names=self.feature_names),
            output_margin=True,
            pred_contribs=True,
        )
        return np.asarray(margin).reshape(-1)[:-1]  # drop bias column

    def top_reasons(self, feats: dict[str, float], k: int = TOP_K) -> list[Reason]:
        """Top-k features by absolute SHAP impact, as plain-language reasons."""
        contribs = self.contributions(feats)
        order = np.argsort(-np.abs(contribs))[:k]
        reasons: list[Reason] = []
        for idx in order:
            name = self.feature_names[int(idx)]
            val = float(feats.get(name, 0.0))
            reasons.append(
                Reason(
                    feature=name,
                    value=val,
                    impact=float(contribs[int(idx)]),
                    text=humanize(name, val),
                )
            )
        return reasons


def reasons_to_dicts(reasons: list[Reason]) -> list[dict[str, Any]]:
    """JSON-serialisable form for API responses and audit payloads."""
    return [asdict(r) for r in reasons]
