"""Shared test seeding helpers."""

from __future__ import annotations

import math

from sqlalchemy.orm import Session

from services.db import Decision, utcnow


def seed_decisions(engine, n: int = 12) -> None:
    """Insert a spread of decisions across APPROVE/REVIEW/BLOCK with features."""
    with Session(engine) as s:
        for i in range(n):
            score = (i + 1) / (n + 1)
            decision = "BLOCK" if score > 0.8 else "REVIEW" if score > 0.4 else "APPROVE"
            s.add(
                Decision(
                    id=f"dec{i:04d}",
                    txn_id=f"txn{i:04d}",
                    payer_id=f"p{i % 4}",
                    payee_id=f"q{i % 3}",
                    amount=100.0 * (i + 1),
                    score=score,
                    decision=decision,
                    rule=None,
                    reasons=[
                        {
                            "feature": "amount_zscore",
                            "value": score * 10,
                            "impact": score,
                            "text": f"Amount is {score * 10:.0f}x higher",
                        }
                    ],
                    features={
                        "amount_log": math.log1p(100 * (i + 1)),
                        "amount_zscore": score * 10,
                        "payer_txn_cnt_1m": score * 5,
                    },
                    latency_ms=20.0 + i,
                    model_version="test",
                    created_at=utcnow(),
                )
            )
        s.commit()
