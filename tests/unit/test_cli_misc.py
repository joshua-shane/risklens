"""Coverage for CLI entrypoints and plotting helpers."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from audit.verify import main as verify_main
from services.simulator.generate import main as gen_main


def test_simulator_cli_csv(tmp_path, capsys) -> None:
    out = tmp_path / "txns.csv"
    assert gen_main(["--rows", "200", "--seed", "9", "--out", str(out)]) == 0
    df = pd.read_csv(out)
    assert len(df) == 200 and df["is_fraud"].sum() >= 1


def test_simulator_cli_stdout(capsys) -> None:
    assert gen_main(["--rows", "5", "--seed", "1"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 5
    assert json.loads(lines[0])["payer_id"].startswith("payer_")


def test_save_plots(tmp_path) -> None:
    from ml.evaluate import save_plots

    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200, dtype=int), np.ones(20, dtype=int)]
    s = np.r_[rng.uniform(0, 0.4, 200), rng.uniform(0.5, 1.0, 20)]
    paths = save_plots(y, s, str(tmp_path), prefix="t")
    assert len(paths) == 2
    from pathlib import Path

    assert all(Path(p).exists() for p in paths)


def _mk_audit_db(dir_path, name: str, tamper: bool) -> str:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    from audit.log import AuditLog
    from services.db import init_db

    dir_path.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{dir_path / name}"
    engine = create_engine(url)
    init_db(engine)
    log = AuditLog(sessionmaker(bind=engine), checkpoint_every=5)
    for i in range(12):
        log.append(f"d{i}", {"decision_id": f"d{i}", "amount": i})
    if tamper:
        with engine.begin() as c:
            c.execute(text("DELETE FROM audit_log WHERE seq = 4"))
    return url


def test_publish_stream_fakeredis(monkeypatch) -> None:
    import fakeredis

    import services.simulator.generate as gen
    from ml.data.simulator import TransactionSimulator

    fake = fakeredis.FakeStrictRedis()
    monkeypatch.setattr(
        gen.redis, "Redis", type("R", (), {"from_url": staticmethod(lambda url: fake)})
    )
    rows = TransactionSimulator(seed=4, fraud_rate=0.05).generate(30)
    assert gen.publish_stream(rows, "redis://fake", stream="t") == 30
    assert fake.xlen("t") == 30


def test_verify_cli_clean(tmp_path) -> None:
    url = _mk_audit_db(tmp_path, "clean.db", tamper=False)
    assert verify_main(["--database-url", url]) == 0


def test_verify_cli_detects_deletion(tmp_path) -> None:
    url = _mk_audit_db(tmp_path, "tampered.db", tamper=True)
    assert verify_main(["--database-url", url]) == 1
