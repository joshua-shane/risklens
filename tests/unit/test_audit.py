"""Merkle tree, audit log and tamper-detection tests (SQLite-backed)."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from audit.log import AuditLog
from audit.merkle import (
    ProofStep,
    canonical_json,
    inclusion_proof,
    leaf_hash,
    merkle_root,
    sha256_hex,
    verify_proof,
)
from audit.verify import verify_log
from services.db import AuditEntry, init_db


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})


def test_single_leaf_root_is_leaf() -> None:
    h = leaf_hash({"x": 1})
    assert merkle_root([h]) == h


def test_root_is_stable_and_odd_duplication() -> None:
    hs = [sha256_hex(bytes([i])) for i in range(5)]
    assert merkle_root(hs) == merkle_root(list(hs))
    assert merkle_root(hs) != merkle_root(hs[:4])


@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 13, 16])
def test_inclusion_proofs(n: int) -> None:
    hs = [sha256_hex(f"leaf-{i}".encode()) for i in range(n)]
    root = merkle_root(hs)
    for idx in range(n):
        proof = inclusion_proof(hs, idx)
        assert verify_proof(hs[idx], proof, root)
        assert not verify_proof(hs[idx] + "0", proof, root)  # altered leaf rejected


def test_proof_index_out_of_range() -> None:
    with pytest.raises(IndexError):
        inclusion_proof(["a"], 1)


@pytest.fixture()
def audit(tmp_path) -> tuple[AuditLog, Session]:
    engine = create_engine(f"sqlite:///{tmp_path / 'audit.db'}")
    init_db(engine)
    log = AuditLog(sessionmaker(bind=engine), checkpoint_every=10)
    return log, Session(engine)


def _seed(log: AuditLog, n: int = 25) -> None:
    for i in range(n):
        log.append(f"d{i:04d}", {"decision_id": f"d{i:04d}", "amount": 100 + i, "seq": i})


def test_append_and_checkpoint(audit) -> None:
    log, _ = audit
    _seed(log)
    stats = log.stats()
    assert stats == {"entries": 25, "checkpoints": 2}


def test_clean_log_verifies(audit) -> None:
    log, session = audit
    _seed(log)
    assert verify_log(session) == []


def test_proof_roundtrip(audit) -> None:
    log, _ = audit
    _seed(log)
    proof = log.proof_for_decision("d0003")
    assert proof is not None
    ok = verify_proof(
        proof["computed_leaf_hash"], [ProofStep(**p) for p in proof["proof"]], proof["root"]
    )
    assert ok and proof["stored_leaf_hash"] == proof["computed_leaf_hash"]


def test_detects_payload_edit(audit) -> None:
    log, session = audit
    _seed(log)
    row = session.scalar(select(AuditEntry).where(AuditEntry.seq == 7))
    payload = dict(row.payload)
    payload["amount"] = 999_999  # attacker rewrites a decision
    session.execute(
        text("UPDATE audit_log SET payload = :p WHERE seq = 7"),
        {"p": json.dumps(payload)},
    )
    session.commit()
    issues = verify_log(session)
    assert any(i.kind == "payload_edit" and i.seq == 7 for i in issues)


def test_detects_leaf_hash_edit(audit) -> None:
    log, session = audit
    _seed(log)
    session.execute(text("UPDATE audit_log SET leaf_hash = :h WHERE seq = 3"), {"h": "0" * 64})
    session.commit()
    assert any(i.kind in ("payload_edit", "root_mismatch") for i in verify_log(session))


def test_detects_row_deletion(audit) -> None:
    log, session = audit
    _seed(log)
    session.execute(text("DELETE FROM audit_log WHERE seq = 12"))
    session.commit()
    issues = verify_log(session)
    assert any(i.kind in ("gap", "deleted_rows", "root_mismatch") for i in issues)


def test_detects_root_replacement(audit) -> None:
    """Attacker edits payload AND fixes the leaf hash — checkpoint root catches it."""
    log, session = audit
    _seed(log)
    row = session.scalar(select(AuditEntry).where(AuditEntry.seq == 5))
    payload = dict(row.payload)
    payload["decision"] = "APPROVE"
    row.payload = payload
    row.leaf_hash = leaf_hash(payload)  # consistent row-level forgery
    session.commit()
    issues = verify_log(session)
    assert any(i.kind == "root_mismatch" for i in issues)
