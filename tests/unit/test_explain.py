"""SHAP explanation tests using a tiny trained model."""

from __future__ import annotations

import numpy as np
import pytest

from ml.explain import Explainer, Reason, humanize, reasons_to_dicts
from ml.features import FEATURE_NAMES


@pytest.fixture(scope="module")
def explainer(tmp_path_factory) -> Explainer:
    from xgboost import XGBClassifier

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    y = (X[:, 1] + rng.normal(scale=0.3, size=300) > 1.5).astype(int)
    clf = XGBClassifier(n_estimators=30, max_depth=3, eval_metric="logloss", random_state=0)
    clf.fit(X, y)
    path = tmp_path_factory.mktemp("m") / "m.json"
    clf.save_model(str(path))
    return Explainer(path, list(FEATURE_NAMES))


def test_humanize_templates() -> None:
    assert "8x higher" in humanize("amount_zscore", 7.0)
    assert "velocity burst" in humanize("payer_txn_cnt_1m", 9.0)
    assert "First-ever" in humanize("is_new_payee", 1.0)
    assert "mule" in humanize("payee_payer_cnt_1h", 12.0)
    assert "odd hours" in humanize("is_night", 1.0)
    assert humanize("unknown_feat", 1.0).startswith("unknown_feat")


def test_top_reasons_shape(explainer: Explainer) -> None:
    vals = np.random.default_rng(2).normal(size=len(FEATURE_NAMES))
    feats = {n: float(v) for n, v in zip(FEATURE_NAMES, vals, strict=True)}
    feats["amount_zscore"] = 9.0
    reasons = explainer.top_reasons(feats, k=5)
    assert len(reasons) == 5
    assert all(isinstance(r, Reason) for r in reasons)
    impacts = [abs(r.impact) for r in reasons]
    assert impacts == sorted(impacts, reverse=True)  # ranked by |shap|


def test_extreme_value_surfaces(explainer: Explainer) -> None:
    base = dict.fromkeys(FEATURE_NAMES, 0.0)
    base["amount_zscore"] = 50.0
    top = {r.feature for r in explainer.top_reasons(base, k=3)}
    assert "amount_zscore" in top


def test_reasons_serialisable(explainer: Explainer) -> None:
    import json

    feats = dict.fromkeys(FEATURE_NAMES, 1.0)
    payload = reasons_to_dicts(explainer.top_reasons(feats))
    assert json.loads(json.dumps(payload))[0]["text"]


def test_shap_package_path_agrees_with_native(explainer: Explainer) -> None:
    """shap.TreeExplainer values match XGBoost's native TreeSHAP contribs."""
    shap = pytest.importorskip("shap")
    feats = dict.fromkeys(FEATURE_NAMES, 2.0)
    native = explainer.contributions(feats)
    explainer._explainer = shap.TreeExplainer(explainer.booster)
    via_shap = explainer.contributions(feats)
    assert np.argmax(np.abs(native)) == np.argmax(np.abs(via_shap))
    assert np.allclose(native, via_shap, atol=1e-4)
