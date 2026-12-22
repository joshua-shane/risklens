"""Decision API end-to-end tests (TestClient + SQLite + fakeredis + real model)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.api.app.config import Settings
from services.api.app.main import build_pipeline, create_app

HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    from ml.train import train

    out = tmp_path_factory.mktemp("apimodel")
    train(
        "synthetic",
        rows=3_000,
        seed=21,
        fraud_rate=0.04,
        output=str(out),
        use_mlflow=False,
        smote=False,
    )
    return out


def make_client(model_dir: Path, tmp_path: Path, **over) -> TestClient:
    tmp_path.mkdir(parents=True, exist_ok=True)
    defaults = {
        "database_url": f"sqlite:///{tmp_path / 'api.db'}",
        "use_fakeredis": True,
        "model_path": str(model_dir / "xgb_fraud.json"),
        "metadata_path": str(model_dir / "metadata.json"),
        "api_keys": "test-key,other-key",
        "rate_limit_rps": 10_000,
        "rate_limit_burst": 10_000,
        "checkpoint_every": 2,
    }
    settings = Settings(**{**defaults, **over})
    pipeline = build_pipeline(settings)
    app = create_app(settings, pipeline)
    return TestClient(app)


def txn(**over) -> dict:
    base = {
        "txn_id": "api-t1",
        "payer_id": "p_api",
        "payee_id": "q_api",
        "amount": 250.0,
        "timestamp": "2026-03-01T10:00:00Z",
        "device_id": "dev_a",
        "geo": "blr",
        "channel": "P2P",
        "is_new_payee": True,
    }
    base.update(over)
    return base


def test_request_id_minted_and_echoed(make_client_only) -> None:
    r = make_client_only.get("/health")
    assert len(r.headers.get("X-Request-Id", "")) == 16
    r2 = make_client_only.get("/health", headers={"X-Request-Id": "trace-abc"})
    assert r2.headers["X-Request-Id"] == "trace-abc"


def test_health_is_public(make_client_only) -> None:
    client = make_client_only
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_requires_api_key(make_client_only) -> None:
    assert make_client_only.post("/v1/score", json=txn()).status_code == 401
    assert (
        make_client_only.post("/v1/score", json=txn(), headers={"X-API-Key": "nope"}).status_code
        == 401
    )


def test_score_happy_path(make_client_only) -> None:
    r = make_client_only.post("/v1/score", json=txn(), headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert 0.0 <= body["score"] <= 1.0
    assert body["latency_ms"] < 100  # budget per request (warm, local)
    assert isinstance(body["reasons"], list)
    assert body["decision_id"]


def test_validation_rejects_bad_amount(make_client_only) -> None:
    assert (
        make_client_only.post("/v1/score", json=txn(amount=0), headers=HEADERS).status_code == 422
    )
    assert (
        make_client_only.post("/v1/score", json=txn(channel="CASH"), headers=HEADERS).status_code
        == 422
    )


def test_hard_rule_amount_block(make_client_only) -> None:
    r = make_client_only.post("/v1/score", json=txn(amount=150_000), headers=HEADERS)
    body = r.json()
    assert body["decision"] == "BLOCK"
    assert body["rule"] and "exceeds hard cap" in body["rule"]


def test_velocity_rule_block(make_client_only) -> None:
    t0 = 1_770_000_000.0
    for i in range(16):
        r = make_client_only.post(
            "/v1/score",
            json=txn(txn_id=f"v{i}", payer_id="speedy", timestamp=t0 + i, amount=50),
            headers=HEADERS,
        )
        body = r.json()
        if i == 15:
            assert body["decision"] == "BLOCK" and "Velocity" in (body["rule"] or "")


def test_idempotency_replay(make_client_only) -> None:
    h = {**HEADERS, "Idempotency-Key": "same-key"}
    a = make_client_only.post("/v1/score", json=txn(), headers=h).json()
    b = make_client_only.post("/v1/score", json=txn(), headers=h).json()
    assert a["decision_id"] == b["decision_id"]
    assert b["replayed"] is True


def test_get_decision_detail(make_client_only) -> None:
    d = make_client_only.post("/v1/score", json=txn(), headers=HEADERS).json()
    r = make_client_only.get(f"/v1/decisions/{d['decision_id']}", headers=HEADERS)
    assert r.status_code == 200
    detail = r.json()
    assert detail["features"] and set(detail["reasons"][0]) == {
        "feature",
        "value",
        "impact",
        "text",
    }
    assert make_client_only.get("/v1/decisions/missing", headers=HEADERS).status_code == 404


def test_list_decisions(make_client_only) -> None:
    for i in range(3):
        make_client_only.post("/v1/score", json=txn(txn_id=f"L{i}"), headers=HEADERS)
    r = make_client_only.get("/v1/decisions?limit=2", headers=HEADERS)
    assert r.status_code == 200 and len(r.json()) == 2
    filt = make_client_only.get("/v1/decisions?decision=BLOCK", headers=HEADERS).json()
    assert all(d["decision"] == "BLOCK" for d in filt)
    assert make_client_only.get("/v1/decisions?decision=nope", headers=HEADERS).status_code == 422


def test_audit_proof_endpoint(make_client_only) -> None:
    ids = [
        make_client_only.post("/v1/score", json=txn(txn_id=f"a{i}"), headers=HEADERS).json()[
            "decision_id"
        ]
        for i in range(2)  # checkpoint_every=2 -> checkpoint after second
    ]
    r = make_client_only.get(f"/v1/audit/proof/{ids[0]}", headers=HEADERS)
    assert r.status_code == 200
    proof = r.json()
    assert proof["valid"] is True
    assert proof["stored_leaf_hash"] == proof["computed_leaf_hash"]
    # third decision is newer than the checkpoint -> no proof yet
    d3 = make_client_only.post("/v1/score", json=txn(txn_id="a9"), headers=HEADERS).json()[
        "decision_id"
    ]
    assert make_client_only.get(f"/v1/audit/proof/{d3}", headers=HEADERS).status_code == 404


def test_metrics_prometheus(make_client_only) -> None:
    make_client_only.post("/v1/score", json=txn(), headers=HEADERS)
    r = make_client_only.get("/metrics")
    assert r.status_code == 200
    assert "risklens_decisions_total" in r.text
    assert "risklens_decision_latency_ms_bucket" in r.text


def test_rate_limit_429(model_dir, tmp_path) -> None:
    client = make_client(model_dir, tmp_path / "rl", rate_limit_rps=1.0, rate_limit_burst=2.0)
    codes = [
        client.post("/v1/score", json=txn(txn_id=f"r{i}"), headers=HEADERS).status_code
        for i in range(4)
    ]
    assert codes[:2] == [200, 200]
    assert 429 in codes[2:]


@pytest.fixture()
def make_client_only(model_dir, tmp_path) -> TestClient:
    return make_client(model_dir, tmp_path)
