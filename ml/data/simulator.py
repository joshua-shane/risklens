"""Synthetic UPI transaction simulator with injected fraud patterns.

Produces realistic payer/payee behaviour (lognormal amounts, day/night activity,
home devices and cities) and four fraud patterns: velocity bursts, new-device
high-amount transfers, mule rings and odd-hour transfers. All data is synthetic;
no real PII.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

CHANNELS = ("P2P", "QR", "BT", "UPI_COLLECT", "APP")
CHANNEL_PROBS = (0.45, 0.25, 0.12, 0.10, 0.08)
MERCHANT_CATEGORIES = (
    "none",
    "groceries",
    "entertainment",
    "utilities",
    "recharges",
    "wallets",
    "financial_services",
)
GEOS = ("blr", "del", "mun", "hyd", "che", "kol", "pun", "acd")

FRAUD_PATTERNS = ("velocity_burst", "new_device_high_amount", "mule_ring", "odd_hour")

#: Hard cap used by both the simulator and the rules engine.
MAX_AMOUNT = 100_000.0

_START = np.datetime64("2026-01-01T00:00:00", "s")


@dataclass
class _PayerState:
    """Per-payer mutable state used while generating a stream."""

    device_idx: int = 0
    home_geo: str = "blr"
    payees: set[str] = field(default_factory=set)


def _txn_id(seed: int, seq: int) -> str:
    digest = hashlib.sha256(f"{seed}:{seq}".encode()).hexdigest()[:16]
    return f"txn_{digest}"


def _amount(rng: np.random.Generator, boost: float = 1.0) -> float:
    """Lognormal UPI-like amount (median ~300, long tail), capped at MAX_AMOUNT."""
    return float(min(MAX_AMOUNT * boost, rng.lognormal(mean=5.7, sigma=1.1) * boost))


def _base_record(
    rng: np.random.Generator,
    seed: int,
    seq: int,
    payer: str,
    state: _PayerState,
    payee: str,
    ts: np.datetime64,
    *,
    amount: float,
    new_device: bool,
) -> dict[str, Any]:
    device = f"dev_{payer}_{state.device_idx if not new_device else state.device_idx + 99}"
    geo = state.home_geo if not new_device else GEOS[int(rng.integers(len(GEOS)))]
    channel = str(rng.choice(CHANNELS, p=CHANNEL_PROBS))
    is_p2p = channel == "P2P"
    category = (
        "none"
        if is_p2p
        else str(rng.choice(MERCHANT_CATEGORIES[1:], p=(0.28, 0.18, 0.16, 0.16, 0.11, 0.11)))
    )
    return {
        "txn_id": _txn_id(seed, seq),
        "payer_id": payer,
        "payee_id": payee,
        "amount": round(amount, 2),
        "timestamp": ts.astype("datetime64[s]").item().isoformat() + "Z",
        "device_id": device,
        "geo": geo,
        "channel": channel,
        "merchant_category": category,
        "is_new_payee": payee not in state.payees,
        "is_fraud": False,
        "fraud_pattern": None,
    }


def _advance_state(state: _PayerState, payee: str, rng: np.random.Generator) -> None:
    state.payees.add(payee)
    if rng.random() < 0.03:  # occasional device upgrade
        state.device_idx += 1


class TransactionSimulator:
    """Deterministic synthetic UPI transaction generator."""

    def __init__(
        self,
        seed: int = 7,
        n_payers: int = 2_000,
        n_payees: int = 300,
        fraud_rate: float = 0.01,
    ) -> None:
        if not 0.0 <= fraud_rate <= 0.2:
            raise ValueError("fraud_rate must be within [0, 0.2]")
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.n_payers = n_payers
        self.n_payees = n_payees
        self.fraud_rate = fraud_rate
        self._states: dict[str, _PayerState] = {}
        self._ts = _START
        self._seq = 0
        self._span_s = 0.0
        self._n_total = 0

    # -- state helpers -------------------------------------------------
    def _payer(self, idx: int | None = None) -> tuple[str, _PayerState]:
        num = int(self.rng.integers(self.n_payers)) if idx is None else idx
        pid = f"payer_{num:05d}"
        state = self._states.get(pid)
        if state is None:
            state = _PayerState(home_geo=GEOS[int(self.rng.integers(len(GEOS)))])
            self._states[pid] = state
        return pid, state

    def _payee(self) -> str:
        return f"payee_{int(self.rng.integers(self.n_payees)):04d}"

    def _tick(self) -> np.datetime64:
        """Advance the clock by an exponential gap sized to fill the target span."""
        mean = self._span_s / max(self._n_total, 1) or 20.0
        gap = self.rng.exponential(max(mean, 1.0))
        self._ts = self._ts + np.timedelta64(max(1, int(gap)), "s")
        return self._ts

    def _random_time(self) -> np.datetime64:
        """Uniform timestamp inside the stream window (fraud episodes)."""
        return _START + np.timedelta64(int(self.rng.uniform(0, max(self._span_s, 3600.0))), "s")

    # -- fraud generators ----------------------------------------------
    def _velocity_burst(self, remaining: int) -> Iterator[dict[str, Any]]:
        payer, state = self._payer()
        n = min(int(self.rng.integers(8, 13)), max(8, remaining))
        payee = self._payee()
        start = self._random_time()
        offset = 0
        for _ in range(n):
            offset += int(self.rng.integers(1, 6))  # sub-5s cadence keeps bursts < 60s
            rec = _base_record(
                self.rng,
                self.seed,
                self._seq,
                payer,
                state,
                payee,
                start + np.timedelta64(offset, "s"),
                amount=_amount(self.rng, boost=3.0),
                new_device=False,
            )
            rec.update(is_fraud=True, fraud_pattern="velocity_burst")
            self._seq += 1
            yield rec
        _advance_state(state, payee, self.rng)

    def _new_device_high(self, remaining: int) -> Iterator[dict[str, Any]]:
        payer, state = self._payer()
        payee = self._payee()
        rec = _base_record(
            self.rng,
            self.seed,
            self._seq,
            payer,
            state,
            payee,
            self._random_time(),
            amount=float(self.rng.uniform(40_000, 95_000)),
            new_device=True,
        )
        rec.update(is_fraud=True, fraud_pattern="new_device_high_amount")
        self._seq += 1
        _advance_state(state, payee, self.rng)
        yield rec

    def _mule_ring(self, remaining: int) -> Iterator[dict[str, Any]]:
        mule = f"payee_mule_{int(self.rng.integers(6)):02d}"
        n = min(int(self.rng.integers(10, 16)), max(4, remaining))
        start = self._random_time()
        for _ in range(n):
            payer, state = self._payer(idx=int(self.rng.integers(self.n_payers)))
            rec = _base_record(
                self.rng,
                self.seed,
                self._seq,
                payer,
                state,
                mule,
                start + np.timedelta64(int(self.rng.uniform(0, 300)), "s"),
                amount=float(self.rng.uniform(8_000, 25_000)),
                new_device=False,
            )
            rec.update(is_fraud=True, fraud_pattern="mule_ring")
            self._seq += 1
            _advance_state(state, mule, self.rng)
            yield rec

    def _odd_hour(self, remaining: int) -> Iterator[dict[str, Any]]:
        payer, state = self._payer()
        payee = self._payee()
        hour = int(self.rng.integers(1, 5))  # 01:00-04:59 UTC-ish
        base = self._random_time().astype("datetime64[D]")
        ts = base + np.timedelta64(hour, "h") + np.timedelta64(int(self.rng.integers(60)), "m")
        rec = _base_record(
            self.rng,
            self.seed,
            self._seq,
            payer,
            state,
            payee,
            ts,
            amount=float(self.rng.uniform(15_000, 60_000)),
            new_device=False,
        )
        rec.update(is_fraud=True, fraud_pattern="odd_hour")
        self._seq += 1
        _advance_state(state, payee, self.rng)
        yield rec

    _PATTERN_GEN = {
        "velocity_burst": _velocity_burst,
        "new_device_high_amount": _new_device_high,
        "mule_ring": _mule_ring,
        "odd_hour": _odd_hour,
    }

    # -- public API ------------------------------------------------------
    def stream(self, n: int) -> Iterator[dict[str, Any]]:
        """Yield exactly n transactions with ~fraud_rate labelled fraud.

        Fraud episodes are capped at the remaining fraud budget so the final
        labelled-fraud share lands close to fraud_rate.
        """
        emitted = 0
        fraud = 0
        target = max(1, round(n * self.fraud_rate))
        self._n_total = n
        self._span_s = n * 20.0
        self._ts = _START
        while emitted < n:
            if fraud < target and self.rng.random() < self.fraud_rate * 2.0:
                pattern = FRAUD_PATTERNS[int(self.rng.integers(len(FRAUD_PATTERNS)))]
                for rec in self._PATTERN_GEN[pattern](self, target - fraud):
                    if emitted >= n or fraud >= target:
                        break
                    emitted += 1
                    fraud += 1
                    yield rec
            else:
                payer, state = self._payer()
                payee = self._payee()
                rec = _base_record(
                    self.rng,
                    self.seed,
                    self._seq,
                    payer,
                    state,
                    payee,
                    self._tick(),
                    amount=_amount(self.rng),
                    new_device=self.rng.random() < 0.02,
                )
                self._seq += 1
                _advance_state(state, payee, self.rng)
                emitted += 1
                yield rec

    def generate(self, n: int) -> list[dict[str, Any]]:
        """Generate n transactions as dicts, sorted by timestamp."""
        return sorted(self.stream(n), key=lambda r: r["timestamp"])


def generate_dataframe(n: int, seed: int = 7, fraud_rate: float = 0.01):
    """Convenience wrapper returning a pandas DataFrame."""
    import pandas as pd

    return pd.DataFrame(TransactionSimulator(seed=seed, fraud_rate=fraud_rate).generate(n))
