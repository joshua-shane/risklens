"""Worker consume-batch tests on fakeredis + SQLite (no live services needed)."""

from __future__ import annotations

import json
from pathlib import Path

import fakeredis
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.api.app.config import Settings
from services.api.app.main import build_pipeline
from services.db import Decision, init_db
from services.worker.consumer import consume_batch, ensure_group


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    from ml.train import train

    out = tmp_path_factory.mktemp("wmodel")
    train(
        "synthetic",
        rows=2_500,
        seed=31,
        fraud_rate=0.05,
        output=str(out),
        use_mlflow=False,
        smote=False,
    )
    return out


def test_consume_batch_scores_and_acks(model_dir, tmp_path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'worker.db'}",
        use_fakeredis=True,
        model_path=str(model_dir / "xgb_fraud.json"),
        metadata_path=str(model_dir / "metadata.json"),
    )
    pipeline = build_pipeline(settings)
    r: fakeredis.FakeStrictRedis = pipeline.features.redis
    ensure_group(r)
    for i in range(5):
        r.xadd(
            "risklens:txns",
            {
                "payload": json.dumps(
                    {
                        "txn_id": f"w{i}",
                        "payer_id": "p1",
                        "payee_id": "q1",
                        "amount": 100 + i,
                        "timestamp": 1_770_000_000 + i,
                        "device_id": "d1",
                        "geo": "blr",
                        "channel": "P2P",
                        "is_new_payee": False,
                    }
                )
            },
        )
    assert consume_batch(pipeline, r, count=10, block_ms=10) == 5

    init_db(pipeline.engine)
    with Session(pipeline.engine) as s:
        assert s.scalar(select(func.count(Decision.id))) == 5
    # stream fully acked: no further pending entries
    pending = r.xpending("risklens:txns", "scorers")
    assert pending["pending"] == 0


def test_bad_payload_is_skipped_not_fatal(model_dir, tmp_path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'bad.db'}",
        use_fakeredis=True,
        model_path=str(model_dir / "xgb_fraud.json"),
        metadata_path=str(model_dir / "metadata.json"),
    )
    pipeline = build_pipeline(settings)
    r = pipeline.features.redis
    ensure_group(r)
    r.xadd("risklens:txns", {"payload": "not-json{"})
    assert consume_batch(pipeline, r, count=5, block_ms=10) == 1
    with Session(pipeline.engine) as s:
        assert s.scalar(select(func.count(Decision.id))) == 0
