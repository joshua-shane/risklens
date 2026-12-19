"""Append-only, checkpointed audit log backed by the decisions database.

Every decision payload becomes a Merkle leaf (audit_log table). Periodically a
cumulative checkpoint stores the root over leaves 1..N, enabling inclusion
proofs for any decision and tamper detection for edits *and* deletions.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from audit.merkle import checkpoint, inclusion_proof, leaf_hash
from services.db import AuditCheckpoint, AuditEntry


class AuditLog:
    """Append decisions and produce verification artifacts."""

    def __init__(self, session_factory: sessionmaker[Session], checkpoint_every: int = 10) -> None:
        self.session_factory = session_factory
        self.checkpoint_every = checkpoint_every

    def append(
        self, decision_id: str, payload: dict[str, Any], session: Session | None = None
    ) -> int:
        """Insert one leaf; returns its sequence number. Checkpoints on schedule.

        Pass an open `session` to join the caller's transaction (single-writer
        databases like SQLite need this); otherwise a fresh session commits.
        """
        if session is not None:
            return self._append_in(session, decision_id, payload)
        with self.session_factory() as s:
            seq = self._append_in(s, decision_id, payload)
            s.commit()
            return seq

    def _append_in(self, s: Session, decision_id: str, payload: dict[str, Any]) -> int:
        entry = AuditEntry(decision_id=decision_id, leaf_hash=leaf_hash(payload), payload=payload)
        s.add(entry)
        s.flush()
        seq = int(entry.seq)
        if seq % self.checkpoint_every == 0:
            self._write_checkpoint(s, seq)
        return seq

    def _write_checkpoint(self, s: Session, end_seq: int) -> None:
        leaves = self._leaf_hashes(s, 1, end_seq)
        cp = checkpoint(leaves)
        s.add(
            AuditCheckpoint(
                start_seq=1, end_seq=end_seq, root=cp["root"], size_hash=cp["size_hash"]
            )
        )

    @staticmethod
    def _leaf_hashes(s: Session, start: int, end: int) -> list[str]:
        rows = s.scalars(
            select(AuditEntry.leaf_hash)
            .where(AuditEntry.seq >= start, AuditEntry.seq <= end)
            .order_by(AuditEntry.seq)
        ).all()
        return list(rows)

    def latest_checkpoint(self) -> AuditCheckpoint | None:
        with self.session_factory() as s:
            return s.scalar(
                select(AuditCheckpoint).order_by(AuditCheckpoint.end_seq.desc()).limit(1)
            )

    def proof_for_decision(self, decision_id: str) -> dict[str, Any] | None:
        """Inclusion proof for a decision against the latest checkpoint root."""
        cp = self.latest_checkpoint()
        if cp is None:
            return None
        with self.session_factory() as s:
            entry = s.scalar(select(AuditEntry).where(AuditEntry.decision_id == decision_id))
            if entry is None:
                return None
            leaves = self._leaf_hashes(s, cp.start_seq, cp.end_seq)
            idx = entry.seq - cp.start_seq
            if not 0 <= idx < len(leaves):
                return None  # decision is newer than the last checkpoint
            return {
                "decision_id": decision_id,
                "seq": entry.seq,
                "stored_leaf_hash": entry.leaf_hash,
                "computed_leaf_hash": leaf_hash(entry.payload),
                "root": cp.root,
                "checkpoint_end_seq": cp.end_seq,
                "proof": [vars(st) for st in inclusion_proof(leaves, idx)],
            }

    def stats(self) -> dict[str, int]:
        with self.session_factory() as s:
            return {
                "entries": int(s.scalar(select(func.count(AuditEntry.seq))) or 0),
                "checkpoints": int(s.scalar(select(func.count(AuditCheckpoint.id))) or 0),
            }
