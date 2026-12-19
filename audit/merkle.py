"""Merkle-tree primitives for the tamper-evident audit log.

Pure stdlib (hashlib/json). Leaves are SHA-256 over canonical JSON; internal
nodes hash the concatenated child hex digests. Odd levels duplicate the last
node (a common, deterministic bitcoin-style choice).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

HASH_LEN = 64


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding used for leaf hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def leaf_hash(payload: dict[str, Any]) -> str:
    """Hash of one audit record."""
    return sha256_hex(canonical_json(payload))


def _combine(left: str, right: str) -> str:
    return sha256_hex((left + right).encode("ascii"))


def merkle_root(hashes: list[str]) -> str:
    """Root over ordered leaf hashes; empty list hashes to the empty string."""
    if not hashes:
        return sha256_hex(b"")
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [_combine(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


@dataclass(frozen=True)
class ProofStep:
    """One sibling in an inclusion proof."""

    hash: str
    position: str  # "left" = sibling precedes node, "right" = sibling follows


def inclusion_proof(hashes: list[str], index: int) -> list[ProofStep]:
    """Sibling path proving hashes[index] is in the tree rooted at merkle_root(hashes)."""
    if not 0 <= index < len(hashes):
        raise IndexError(f"index {index} out of range for {len(hashes)} leaves")
    level = list(hashes)
    idx = index
    proof: list[ProofStep] = []
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = idx ^ 1
        proof.append(ProofStep(hash=level[sib], position="left" if sib < idx else "right"))
        level = [_combine(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        idx //= 2
    return proof


def verify_proof(leaf: str, proof: list[ProofStep], root: str) -> bool:
    """Recompute the root from a leaf + proof and compare."""
    node = leaf
    for step in proof:
        node = _combine(step.hash, node) if step.position == "left" else _combine(node, step.hash)
    return node == root


def checkpoint(hashes: list[str]) -> dict[str, Any]:
    """Signed-off summary of the full log: root plus size commitment."""
    return {
        "root": merkle_root(hashes),
        "size": len(hashes),
        "size_hash": sha256_hex(str(len(hashes)).encode()),
    }
