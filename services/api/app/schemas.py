"""Pydantic request/response schemas for the decision API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Channel = Literal["P2P", "QR", "BT", "UPI_COLLECT", "APP"]


class TransactionIn(BaseModel):
    """Payment to score; mirrors the simulator's transaction record."""

    txn_id: str = Field(min_length=1, max_length=64)
    payer_id: str = Field(min_length=1, max_length=64)
    payee_id: str = Field(min_length=1, max_length=64)
    amount: float = Field(gt=0, le=10_000_000)
    timestamp: float | str  # epoch seconds or ISO-8601
    device_id: str = Field(min_length=1, max_length=64)
    geo: str = Field(default="blr", max_length=16)
    channel: Channel = "P2P"
    merchant_category: str = Field(default="none", max_length=32)
    is_new_payee: bool = False

    @field_validator("timestamp")
    @classmethod
    def _normalise_ts(cls, v: float | str) -> float | str:
        if isinstance(v, str) and "T" in v:
            from datetime import datetime

            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        return v


class ReasonOut(BaseModel):
    feature: str
    value: float
    impact: float
    text: str


class ScoreResponse(BaseModel):
    decision_id: str
    txn_id: str
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    score: float = Field(ge=0, le=1)
    rule: str | None = None
    reasons: list[ReasonOut]
    latency_ms: float
    audit_seq: int | None = None
    replayed: bool = False


class DecisionDetail(ScoreResponse):
    payer_id: str
    payee_id: str
    amount: float
    features: dict[str, float]
    created_at: str
    model_version: str


class ProofResponse(BaseModel):
    decision_id: str
    seq: int
    stored_leaf_hash: str
    computed_leaf_hash: str
    root: str
    checkpoint_end_seq: int
    proof: list[dict[str, str]]
    valid: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


def decision_row_to_detail(row: Any) -> dict[str, Any]:
    """Map a Decision ORM row to DecisionDetail fields."""
    return {
        "decision_id": row.id,
        "txn_id": row.txn_id,
        "decision": row.decision,
        "score": row.score,
        "rule": row.rule,
        "reasons": row.reasons or [],
        "latency_ms": row.latency_ms,
        "audit_seq": row.audit_seq,
        "payer_id": row.payer_id,
        "payee_id": row.payee_id,
        "amount": row.amount,
        "features": row.features or {},
        "created_at": row.created_at.isoformat(),
        "model_version": row.model_version,
    }
