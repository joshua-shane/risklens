"""Streamlit analyst dashboard: alert queue, SHAP case detail, actions, KPIs, drift.

Run: streamlit run services/dashboard/app.py
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from ml.drift import PSI_ALERT, drift_report
from services.dashboard.queries import case_detail, kpis, save_action, top_cases
from services.db import Decision, engine_from_url, init_db

PREDICTIONS_LOG = "predictions.csv"  # optional CSV for offline drift comparison


@st.cache_resource
def get_session():  # type: ignore[no-untyped-def]  # st.cache_resource wrapper
    engine = engine_from_url(os.environ.get("DATABASE_URL", "sqlite:///risklens.db"))
    init_db(engine)
    return engine


def main() -> None:
    """Dashboard entry."""
    st.set_page_config(page_title="RiskLens", layout="wide")
    st.title("RiskLens — fraud operations console")
    engine = get_session()

    with st.sidebar:
        st.header("Filters")
        min_score = st.slider("Minimum risk score", 0.0, 1.0, 0.30, 0.05)
        limit = st.slider("Queue size", 10, 200, 50, 10)
        if st.button("Refresh"):
            st.cache_resource.clear()

    from sqlalchemy.orm import Session

    with Session(engine) as s:
        k = kpis(s)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Volume", int(k["volume"]))
        c2.metric("Block rate", f"{k['block_rate']:.2%}")
        c3.metric("Review rate", f"{k['review_rate']:.2%}")
        c4.metric("p95 latency", f"{k['p95_latency_ms']:.1f} ms")
        c5.metric("Precision (labelled)", f"{k['precision_labelled']:.2%}")

        queue = pd.DataFrame(top_cases(s, limit=limit, min_score=min_score))
        st.subheader("Alert queue (sorted by risk)")
        if queue.empty:
            st.info("No cases above threshold.")
            return
        st.dataframe(queue, use_container_width=True, hide_index=True)

        sel = st.selectbox("Inspect case", queue["decision_id"].tolist())
        detail = case_detail(s, sel)
        if detail:
            d = detail["decision"]
            col_a, col_b = st.columns([2, 3])
            with col_a:
                st.metric("Risk score", f"{d['score']:.3f}")
                st.json(
                    {
                        "decision": d["decision"],
                        "payer": d["payer_id"],
                        "payee": d["payee_id"],
                        "amount": d["amount"],
                        "rule": d["rule"],
                        "latency_ms": d["latency_ms"],
                    }
                )
            with col_b:
                st.markdown("**Why the model flagged this (SHAP top reasons)**")
                for r in d["reasons"] or []:
                    st.markdown(f"- {r['text']} _(impact {r['impact']:+.3f})_")

            st.subheader("Analyst action")
            a1, a2 = st.columns(2)
            actor = st.text_input("Analyst id", value="analyst")
            note = st.text_input("Note")
            if a1.button("Confirm fraud", key="cf"):
                save_action(s, sel, "confirmed_fraud", actor, note)
                st.success("Labelled as fraud — will feed the retraining queue.")
            if a2.button("False positive", key="fp"):
                save_action(s, sel, "false_positive", actor, note)
            if detail["actions"]:
                st.dataframe(pd.DataFrame(detail["actions"]), hide_index=True)

        with st.expander("Feature drift monitor (PSI)"):
            drift = _drift_panel(engine)
            if drift is not None and not drift.empty:
                st.dataframe(drift, hide_index=True)
                if (drift["psi"] > PSI_ALERT).any():
                    st.error("PSI breach — schedule retraining (ml/retrain.py).")
                else:
                    st.success("All features within drift tolerance.")
            else:
                st.info("No baseline predictions log found (set RISKLENS_PREDICTIONS_CSV).")


def _drift_panel(engine) -> pd.DataFrame | None:  # type: ignore[no-untyped-def]
    """Compare a live sample of stored features against the training baseline CSV."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    path = os.environ.get("RISKLENS_PREDICTIONS_CSV", PREDICTIONS_LOG)
    if not os.path.exists(path):
        return None
    baseline = pd.read_csv(path)
    with Session(engine) as s:
        rows = s.scalars(
            select(Decision.features).order_by(Decision.created_at.desc()).limit(2000)
        ).all()
    live = pd.DataFrame([r for r in rows if r])
    if live.empty:
        return None
    return drift_report(baseline, live)


if __name__ == "__main__":
    main()
