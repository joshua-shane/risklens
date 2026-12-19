"""Integration tests against live Postgres + Redis (CI integration job).

Skipped unless DATABASE_URL and REDIS_URL point at real services. Expects a
trained model at models/xgb_fraud.json (the CI trains a small one first).
"""

from __future__ import annotations

import os
import uuid

import pytest

pytestmark = pytest.mark.integration

needs_services = pytest.mark.skipif(
    not (os.environ.get("DATABASE_URL", "").startswith("postgres") and os.environ.get("REDIS_URL")),
    reason="requires live Postgres + Redis",
)


@needs_services
def test_score_flow_on_real_stack() -> None:
    from fastapi.testclient import TestClient

    from services.api.app.config import Settings
    from services.api.app.main import build_pipeline, create_app

    settings = Settings(use_fakeredis=False, checkpoint_every=2)
    if not os.path.exists(settings.model_path):
        pytest.skip("run `make train` (or CI training step) before integration tests")
    client = TestClient(create_app(settings, build_pipeline(settings)))
    key = next(iter(settings.api_key_set))
    txn = {
        "txn_id": f"int-{uuid.uuid4().hex[:8]}",
        "payer_id": "int_payer",
        "payee_id": "int_payee",
        "amount": 750.0,
        "timestamp": "2026-04-01T10:00:00Z",
        "device_id": "dev1",
        "geo": "blr",
        "channel": "P2P",
        "is_new_payee": True,
    }
    r = client.post("/v1/score", json=txn, headers={"X-API-Key": key})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    d = client.get(f"/v1/decisions/{body['decision_id']}", headers={"X-API-Key": key})
    assert d.status_code == 200


@needs_services
def test_audit_proof_on_real_stack() -> None:
    from fastapi.testclient import TestClient

    from services.api.app.config import Settings
    from services.api.app.main import build_pipeline, create_app

    settings = Settings(use_fakeredis=False, checkpoint_every=2)
    if not os.path.exists(settings.model_path):
        pytest.skip("run `make train` first")
    client = TestClient(create_app(settings, build_pipeline(settings)))
    key = next(iter(settings.api_key_set))
    ids = []
    for i in range(2):
        r = client.post(
            "/v1/score",
            json={
                "txn_id": f"aud-{uuid.uuid4().hex[:8]}-{i}",
                "payer_id": "aud_p",
                "payee_id": "aud_q",
                "amount": 100.0 + i,
                "timestamp": "2026-04-01T11:00:00Z",
                "device_id": "dev1",
                "geo": "blr",
                "channel": "P2P",
                "is_new_payee": False,
            },
            headers={"X-API-Key": key},
        )
        ids.append(r.json()["decision_id"])
    proof = client.get(f"/v1/audit/proof/{ids[0]}", headers={"X-API-Key": key})
    assert proof.status_code == 200 and proof.json()["valid"] is True
