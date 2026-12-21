"""Shared scoring pipeline used by both the API and the stream worker.

Flow per transaction: features (Redis FeatureStore) -> hard rules -> XGBoost
score -> SHAP reasons -> APPROVE/REVIEW/BLOCK -> persist decision -> audit log.
Latency budget: p95 < 100 ms end-to-end.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Engine, select

from ml.decide import RuleConfig, Thresholds, apply_rules, classify
from ml.explain import Explainer, reasons_to_dicts
from ml.features import FEATURE_NAMES, FeatureStore, feature_vector
from services.db import Decision, init_db, make_session_factory

logger = logging.getLogger("risklens.pipeline")


class ScoringPipeline:
    """Stateful scoring service: model, features, audit, persistence."""

    def __init__(
        self,
        engine: Engine,
        redis_client: Any,
        model_path: str | Path,
        metadata_path: str | Path,
        rule_cfg: RuleConfig | None = None,
        audit_log: Any = None,
    ) -> None:
        from xgboost import XGBClassifier

        self.engine = engine
        self.session_factory = make_session_factory(engine)
        self.features = FeatureStore(redis_client)
        self.model = XGBClassifier()
        self.model.load_model(str(model_path))
        self._booster = self.model.get_booster()  # raw API: no sklearn overhead per request
        meta = json.loads(Path(metadata_path).read_text())
        self.feature_names: list[str] = list(meta.get("feature_names", FEATURE_NAMES))
        self.thresholds = Thresholds(
            review=float(meta["thresholds"]["review"]), block=float(meta["thresholds"]["block"])
        )
        self.model_version: str = str(meta.get("trained_at", "dev"))
        self.rule_cfg = rule_cfg or RuleConfig()
        self.audit_log = audit_log
        self.explainer = Explainer(model_path, self.feature_names)
        init_db(engine)

    # -- core -----------------------------------------------------------
    def score(self, txn: dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
        """Score one transaction and persist the decision. Returns the API payload."""
        t0 = time.perf_counter()
        feats = self.features.compute(txn)
        hard = apply_rules(txn, feats, self.rule_cfg)
        reasons: list[dict[str, Any]] = []
        if hard is not None:
            decision, rule, score = hard[0], hard[1], 1.0
            reasons = [{"feature": "rule", "value": 1.0, "impact": 1.0, "text": rule}]
        else:
            rule = None
            x = np.asarray(feature_vector(feats), dtype=np.float32).reshape(1, -1)
            score = float(np.ravel(self._booster.inplace_predict(x, validate_features=False))[0])
            decision = classify(score, self.thresholds)
            reasons = reasons_to_dicts(self.explainer.top_reasons(feats))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision_id = uuid.uuid4().hex
        row = Decision(
            id=decision_id,
            txn_id=str(txn["txn_id"]),
            payer_id=str(txn["payer_id"]),
            payee_id=str(txn["payee_id"]),
            amount=float(txn["amount"]),
            score=score,
            decision=decision,
            rule=rule,
            reasons=reasons,
            features=feats,
            latency_ms=latency_ms,
            model_version=self.model_version,
            idempotency_key=idempotency_key,
        )
        audit_seq: int | None = None
        with self.session_factory() as s:
            s.add(row)
            s.flush()
            if self.audit_log is not None:
                audit_seq = self.audit_log.append(
                    decision_id,
                    {
                        "decision_id": decision_id,
                        "txn_id": row.txn_id,
                        "payer": row.payer_id,
                        "payee": row.payee_id,
                        "amount": row.amount,
                        "score": round(score, 6),
                        "decision": decision,
                        "rule": rule,
                        "reasons": reasons,
                        "latency_ms": round(latency_ms, 3),
                        "ts": time.time(),
                    },
                    session=s,
                )
                row.audit_seq = audit_seq
            s.commit()

        logger.info(
            json.dumps(
                {
                    "event": "decision",
                    "decision_id": decision_id,
                    "txn_id": row.txn_id,
                    "decision": decision,
                    "score": round(score, 4),
                    "latency_ms": round(latency_ms, 2),
                    "rule": rule,
                }
            )
        )
        return {
            "decision_id": decision_id,
            "txn_id": row.txn_id,
            "decision": decision,
            "score": score,
            "rule": rule,
            "reasons": reasons,
            "latency_ms": latency_ms,
            "audit_seq": audit_seq,
        }

    def get_decision(self, decision_id: str) -> Decision | None:
        with self.session_factory() as s:
            return s.get(Decision, decision_id)

    def get_by_idempotency(self, key: str) -> Decision | None:
        with self.session_factory() as s:
            return s.scalar(select(Decision).where(Decision.idempotency_key == key))

    def list_decisions(self, limit: int = 50, decision: str | None = None) -> list[Decision]:
        """Most recent decisions, optionally filtered by outcome."""
        stmt = select(Decision).order_by(Decision.created_at.desc()).limit(min(limit, 500))
        if decision:
            stmt = stmt.where(Decision.decision == decision)
        with self.session_factory() as s:
            return list(s.scalars(stmt))
