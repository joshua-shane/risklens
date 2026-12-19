"""Query layer for the analyst dashboard (pure SQLAlchemy, easily testable)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.db import AnalystAction, Decision


def top_cases(session: Session, limit: int = 50, min_score: float = 0.30) -> list[dict[str, Any]]:
    """Alert queue: highest-risk decisions first."""
    rows = session.scalars(
        select(Decision)
        .where(Decision.score >= min_score)
        .order_by(Decision.score.desc(), Decision.created_at.desc())
        .limit(limit)
    ).all()
    return [
        {
            "decision_id": r.id,
            "txn_id": r.txn_id,
            "payer_id": r.payer_id,
            "payee_id": r.payee_id,
            "amount": r.amount,
            "score": r.score,
            "decision": r.decision,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


def case_detail(session: Session, decision_id: str) -> dict[str, Any] | None:
    """Full decision record plus its analyst history."""
    row = session.get(Decision, decision_id)
    if row is None:
        return None
    actions = session.scalars(
        select(AnalystAction)
        .where(AnalystAction.decision_id == decision_id)
        .order_by(AnalystAction.created_at)
    ).all()
    return {
        "decision": {
            "id": row.id,
            "txn_id": row.txn_id,
            "payer_id": row.payer_id,
            "payee_id": row.payee_id,
            "amount": row.amount,
            "score": row.score,
            "decision": row.decision,
            "rule": row.rule,
            "reasons": row.reasons,
            "features": row.features,
            "latency_ms": row.latency_ms,
            "model_version": row.model_version,
            "created_at": row.created_at.isoformat(),
        },
        "actions": [
            {
                "label": a.label,
                "actor": a.actor,
                "note": a.note,
                "created_at": a.created_at.isoformat(),
            }
            for a in actions
        ],
    }


def save_action(
    session: Session, decision_id: str, label: str, actor: str = "analyst", note: str | None = None
) -> int:
    """Persist an analyst judgement (confirmed_fraud | false_positive)."""
    if label not in {"confirmed_fraud", "false_positive"}:
        raise ValueError(f"unknown label {label!r}")
    if session.get(Decision, decision_id) is None:
        raise KeyError(f"unknown decision {decision_id}")
    action = AnalystAction(decision_id=decision_id, label=label, actor=actor, note=note)
    session.add(action)
    session.commit()
    return int(action.id)


def kpis(session: Session) -> dict[str, float]:
    """Volume, block rate, p95 latency and precision on labelled cases."""
    total = session.scalar(select(func.count(Decision.id))) or 0
    blocked = (
        session.scalar(select(func.count(Decision.id)).where(Decision.decision == "BLOCK")) or 0
    )
    review = (
        session.scalar(select(func.count(Decision.id)).where(Decision.decision == "REVIEW")) or 0
    )
    lat = np.fromiter(
        session.scalars(select(Decision.latency_ms).where(Decision.latency_ms > 0)), float
    )
    labelled = session.execute(
        select(Decision.decision, AnalystAction.label).join(
            AnalystAction, AnalystAction.decision_id == Decision.id
        )
    ).all()
    # "caught" = decision was BLOCK/REVIEW; precision = confirmed_fraud / labelled caught
    caught = [(d, lab) for d, lab in labelled if d in {"BLOCK", "REVIEW"}]
    tp = sum(1 for _, lab in caught if lab == "confirmed_fraud")
    return {
        "volume": float(total),
        "block_rate": blocked / total if total else 0.0,
        "review_rate": review / total if total else 0.0,
        "p95_latency_ms": float(np.percentile(lat, 95)) if lat.size else 0.0,
        "labelled_cases": float(len(labelled)),
        "precision_labelled": tp / len(caught) if caught else 0.0,
    }
