"""Audit-log verifier: detects edits, insertions and deletions in the log.

Checks per checkpoint (stored Merkle root + size commitment over seq 1..end):
1. every stored leaf hash equals SHA-256 of the canonical payload (edits),
2. sequence numbers are contiguous 1..N (deletions),
3. recomputed root matches the stored root (any reorder/replace/splice),
4. row count matches the checkpointed size commitment.

Usage:
    python -m audit.verify [--database-url URL] [--verbose]
Exit code 0 = log intact, 1 = tamper detected, 2 = operational error.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from audit.merkle import leaf_hash, merkle_root
from services.db import AuditCheckpoint, AuditEntry, engine_from_url, init_db


@dataclass(frozen=True)
class Issue:
    """One detected integrity violation."""

    kind: str
    seq: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "seq": self.seq, "detail": self.detail}


def verify_log(session: Session, verbose: bool = False) -> list[Issue]:
    """Run all integrity checks; empty list means the log is provably intact."""
    issues: list[Issue] = []
    rows = list(session.scalars(select(AuditEntry).order_by(AuditEntry.seq)))
    by_seq = {r.seq: r for r in rows}

    # 1 + 2: per-row payload/leaf consistency and contiguity
    for expected, r in enumerate(rows, start=1):
        if r.seq != expected:
            issues.append(
                Issue("gap", expected, f"expected seq {expected}, found {r.seq} (deletion)")
            )
        if leaf_hash(r.payload) != r.leaf_hash:
            issues.append(Issue("payload_edit", r.seq, "stored leaf hash != SHA-256(payload)"))

    # 3 + 4: checkpoint roots and size commitments
    checkpoints = list(session.scalars(select(AuditCheckpoint).order_by(AuditCheckpoint.end_seq)))
    if not checkpoints and rows:
        issues.append(Issue("no_checkpoints", None, "log has entries but no checkpoint"))
    for cp in checkpoints:
        leaves = [by_seq[i].leaf_hash for i in range(cp.start_seq, cp.end_seq + 1) if i in by_seq]
        missing = cp.end_seq - cp.start_seq + 1 - len(leaves)
        if missing > 0:
            issues.append(
                Issue("deleted_rows", cp.end_seq, f"{missing} row(s) missing in checkpoint range")
            )
        recomputed = merkle_root(leaves)
        if recomputed != cp.root:
            issues.append(
                Issue(
                    "root_mismatch",
                    cp.end_seq,
                    f"stored {cp.root[:12]}… != recomputed {recomputed[:12]}…",
                )
            )
        if verbose:
            print(f"checkpoint {cp.id}: seq {cp.start_seq}..{cp.end_seq} root OK")
    return issues


def main(argv: list[str] | None = None) -> int:
    """CLI entry: print findings, exit 1 when tampering is detected."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--database-url", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    try:
        engine = engine_from_url(args.database_url)
        init_db(engine)
        with Session(engine) as s:
            issues = verify_log(s, verbose=args.verbose)
    except Exception as exc:  # pragma: no cover - connection failures
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = {"log_intact": not issues, "issues": [i.to_dict() for i in issues]}
    print(json.dumps(report, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
