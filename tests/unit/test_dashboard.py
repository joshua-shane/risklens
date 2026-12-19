"""Dashboard query-layer tests (SQLite) + Streamlit app import smoke test."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from services.dashboard.queries import case_detail, kpis, save_action, top_cases
from services.db import init_db
from tests.unit.conftest_seed import seed_decisions


@pytest.fixture()
def session(tmp_path) -> Session:
    engine = create_engine(f"sqlite:///{tmp_path / 'dash.db'}")
    init_db(engine)
    seed_decisions(engine)
    return Session(engine)


def test_top_cases_sorted_and_filtered(session: Session) -> None:
    cases = top_cases(session, limit=10, min_score=0.3)
    scores = [c["score"] for c in cases]
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.3 for s in scores)


def test_case_detail_includes_actions(session: Session) -> None:
    d = top_cases(session, limit=1)[0]
    save_action(session, d["decision_id"], "confirmed_fraud", actor="ana", note="mule")
    detail = case_detail(session, d["decision_id"])
    assert detail and detail["actions"][0]["label"] == "confirmed_fraud"
    assert detail["decision"]["reasons"]


def test_save_action_validation(session: Session) -> None:
    with pytest.raises(ValueError):
        save_action(session, "whatever", "maybe_fraud")
    with pytest.raises(KeyError):
        save_action(session, "missing-id", "confirmed_fraud")


def test_kpis(session: Session) -> None:
    d = top_cases(session, limit=1)[0]
    save_action(session, d["decision_id"], "false_positive")
    k = kpis(session)
    assert k["volume"] == 12
    assert 0.0 < k["block_rate"] < 1.0
    assert k["p95_latency_ms"] > 0
    assert k["labelled_cases"] == 1
    assert 0.0 <= k["precision_labelled"] <= 1.0


def test_dashboard_app_importable() -> None:
    pytest.importorskip("streamlit", reason="optional dashboard extra")
    import services.dashboard.app as app_mod

    assert callable(app_mod.main)
