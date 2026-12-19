"""Hard rules and decision thresholds — deterministic first line of defense.

Pure functions so the API and worker apply identical logic and it is trivially
unit-testable. Rules run before the model; a hard block skips scoring entirely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Decision = Literal["APPROVE", "REVIEW", "BLOCK"]

#: Payees that are always blocked regardless of model score.
DEFAULT_BLACKLIST: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RuleConfig:
    """Tunable hard-rule parameters (loaded from env in the services)."""

    max_amount: float = 100_000.0
    blacklist_payees: frozenset[str] = field(default_factory=lambda: DEFAULT_BLACKLIST)
    blacklist_devices: frozenset[str] = field(default_factory=lambda: DEFAULT_BLACKLIST)
    velocity_block_1m: int = 15  # more than this many txns/min is an instant block
    single_txn_cap: float = 100_000.0


@dataclass(frozen=True)
class Thresholds:
    """Probability cutoffs produced by threshold tuning (see ml/train.py)."""

    review: float = 0.40
    block: float = 0.85


def apply_rules(
    txn: dict[str, Any], feats: dict[str, float], cfg: RuleConfig
) -> tuple[Decision, str] | None:
    """Return (BLOCK, reason) if a hard rule fires, else None."""
    if float(txn["amount"]) > cfg.max_amount:
        return ("BLOCK", f"Amount {txn['amount']:.0f} exceeds hard cap {cfg.max_amount:.0f}")
    if txn["payee_id"] in cfg.blacklist_payees:
        return ("BLOCK", f"Payee {txn['payee_id']} is blacklisted")
    if txn["device_id"] in cfg.blacklist_devices:
        return ("BLOCK", f"Device {txn['device_id']} is blacklisted")
    if feats.get("payer_txn_cnt_1m", 0) >= cfg.velocity_block_1m:
        return ("BLOCK", f"Velocity {int(feats['payer_txn_cnt_1m'])} txns/min exceeds cap")
    return None


def classify(score: float, th: Thresholds) -> Decision:
    """Map a fraud probability onto APPROVE / REVIEW / BLOCK."""
    if score >= th.block:
        return "BLOCK"
    if score >= th.review:
        return "REVIEW"
    return "APPROVE"
