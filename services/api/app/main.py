"""RiskLens decision API (FastAPI).

Endpoints:
    POST /v1/score               score a payment  (X-API-Key + Idempotency-Key)
    GET  /v1/decisions/{id}      full decision detail incl. SHAP reasons
    GET  /v1/audit/proof/{id}    Merkle inclusion proof for the decision
    GET  /health                 liveness
    GET  /metrics                Prometheus text format
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from sqlalchemy import Engine

from audit.log import AuditLog
from services.api.app import metrics
from services.api.app.auth import enforce_rate_limit, require_api_key
from services.api.app.config import Settings, get_settings
from services.api.app.logging import configure_logging
from services.api.app.schemas import DecisionDetail, ProofResponse, ScoreResponse, TransactionIn
from services.db import engine_from_url, init_db, make_session_factory
from services.pipeline import ScoringPipeline

logger = logging.getLogger("risklens.api")

AUTH = [Depends(require_api_key), Depends(enforce_rate_limit)]


def make_redis(settings: Settings) -> Any:
    """Real Redis when available; fakeredis for dev/test."""
    if settings.use_fakeredis:
        import fakeredis

        return fakeredis.FakeStrictRedis(decode_responses=False)
    import redis

    return redis.Redis.from_url(settings.redis_url)


def build_pipeline(settings: Settings, engine: Engine | None = None) -> ScoringPipeline:
    engine = engine or engine_from_url(settings.database_url)
    init_db(engine)
    audit = AuditLog(make_session_factory(engine), checkpoint_every=settings.checkpoint_every)
    from ml.decide import RuleConfig

    cfg = RuleConfig(
        max_amount=settings.max_amount,
        velocity_block_1m=settings.velocity_block_1m,
    )
    return ScoringPipeline(
        engine=engine,
        redis_client=make_redis(settings),
        model_path=settings.model_path,
        metadata_path=settings.metadata_path,
        rule_cfg=cfg,
        audit_log=audit if settings.audit_enabled else None,
    )


def create_app(
    settings: Settings | None = None, pipeline: ScoringPipeline | None = None
) -> FastAPI:
    """App factory; tests inject a prebuilt pipeline with a temp DB/model."""
    settings = settings or get_settings()
    configure_logging()
    app = FastAPI(title="RiskLens", version="1.0.0")
    app.state.settings = settings
    app.state.pipeline = pipeline or build_pipeline(settings)

    from services.api.app.auth import TokenBucket

    app.state.limiter = TokenBucket(settings.rate_limit_rps, settings.rate_limit_burst)

    @app.middleware("http")
    async def request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Echo or mint X-Request-Id so logs, responses and support tickets align."""
        rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        return response

    @app.middleware("http")
    async def count_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        if request.url.path.startswith("/v1"):
            metrics.REQUESTS.labels(path=request.url.path, status=response.status_code).inc()
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "env": settings.env}

    @app.get("/metrics")
    def prometheus() -> Response:
        body, ctype = metrics.render()
        return Response(content=body, media_type=ctype)

    @app.post("/v1/score", response_model=ScoreResponse, dependencies=AUTH)
    def score(
        txn: TransactionIn,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> ScoreResponse:
        pipe: ScoringPipeline = app.state.pipeline
        if idempotency_key:
            prev = pipe.get_by_idempotency(idempotency_key)
            if prev is not None:
                metrics.REQUESTS.labels(path="/v1/score/replay", status=200).inc()
                return ScoreResponse(
                    decision_id=prev.id,
                    txn_id=prev.txn_id,
                    decision=prev.decision,
                    score=prev.score,
                    rule=prev.rule,
                    reasons=prev.reasons or [],
                    latency_ms=prev.latency_ms,
                    audit_seq=prev.audit_seq,
                    replayed=True,
                )
        payload = txn.model_dump()
        try:
            out = pipe.score(payload, idempotency_key=idempotency_key)
        except Exception as exc:  # unique-constraint race on the idempotency key
            from sqlalchemy.exc import IntegrityError

            if not isinstance(exc, IntegrityError) or not idempotency_key:
                raise
            prev = pipe.get_by_idempotency(idempotency_key)
            if prev is None:
                raise
            out = {
                "decision_id": prev.id,
                "txn_id": prev.txn_id,
                "decision": prev.decision,
                "score": prev.score,
                "rule": prev.rule,
                "reasons": prev.reasons or [],
                "latency_ms": prev.latency_ms,
                "audit_seq": prev.audit_seq,
            }
        metrics.observe(out["decision"], out["score"], out["latency_ms"])
        return ScoreResponse(**out, replayed=bool(out.get("replayed", False)))

    @app.get("/v1/decisions", response_model=list[DecisionDetail], dependencies=AUTH)
    def list_decisions(
        limit: int = 50, decision: Literal["APPROVE", "REVIEW", "BLOCK"] | None = None
    ) -> list[DecisionDetail]:
        from services.api.app.schemas import decision_row_to_detail

        rows = app.state.pipeline.list_decisions(limit=limit, decision=decision)
        return [DecisionDetail(**decision_row_to_detail(r)) for r in rows]

    @app.get("/v1/decisions/{decision_id}", response_model=DecisionDetail, dependencies=AUTH)
    def get_decision(decision_id: str) -> DecisionDetail:
        from services.api.app.schemas import decision_row_to_detail

        row = app.state.pipeline.get_decision(decision_id)
        if row is None:
            raise HTTPException(status_code=404, detail="decision not found")
        return DecisionDetail(**decision_row_to_detail(row))

    @app.get("/v1/audit/proof/{decision_id}", response_model=ProofResponse, dependencies=AUTH)
    def audit_proof(decision_id: str) -> ProofResponse:
        audit: AuditLog | None = getattr(app.state.pipeline, "audit_log", None)
        if audit is None:
            raise HTTPException(status_code=503, detail="audit log disabled")
        proof = audit.proof_for_decision(decision_id)
        if proof is None:
            raise HTTPException(
                status_code=404, detail="no proof available (unknown or uncheckpointed decision)"
            )
        from audit.merkle import ProofStep, verify_proof

        proof["valid"] = verify_proof(
            proof["computed_leaf_hash"],
            [ProofStep(**p) for p in proof["proof"]],
            proof["root"],
        )
        return ProofResponse(**proof)

    return app


def _stub_app(error: str) -> FastAPI:
    """Minimal app served when the model is not trained yet (make train)."""
    stub = FastAPI(title="RiskLens (unconfigured)")

    @stub.get("/health")
    def health() -> dict[str, str]:
        return {"status": "unconfigured", "error": error}

    return stub


_settings = get_settings()
if Path(_settings.model_path).exists():
    app = create_app(_settings)
else:
    app = _stub_app(f"model not found at {_settings.model_path}; run `make train` first")


def run() -> None:  # pragma: no cover - process entrypoint
    import uvicorn

    uvicorn.run("services.api.app.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    run()
