"""Streaming risk features backed by Redis, shared by training and serving.

The exact same FeatureStore code computes features offline (replayed through a
Redis instance during training) and online (in the API/worker), which prevents
train/serve skew. All state lives under ``rl:`` prefixed keys with TTLs.
"""

from __future__ import annotations

import math
from datetime import UTC
from typing import Any

CHANNELS = ("P2P", "QR", "BT", "UPI_COLLECT", "APP")
FEATURE_NAMES: tuple[str, ...] = (
    "amount_log",
    "amount_zscore",
    "payer_txn_cnt_1m",
    "payer_txn_cnt_5m",
    "payer_txn_cnt_1h",
    "is_new_payee",
    "device_changed",
    "geo_changed",
    "payee_payer_cnt_1h",
    "hour",
    "is_night",
    "channel_idx",
)

_MIN_HISTORY = 5  # fewer prior txns than this => z-score is 0
_WINDOWS = (60, 300, 3600)


def txn_ts(txn: dict[str, Any]) -> float:
    """Epoch seconds for a transaction timestamp (ISO-8601 string or number)."""
    ts = txn["timestamp"]
    if isinstance(ts, (int, float)):
        return float(ts)
    from datetime import datetime

    return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()


class FeatureStore:
    """Computes per-payer/payee rolling features from Redis state.

    Counts exclude the current transaction (they describe the history *before*
    this payment), so offline replay and online scoring agree.
    """

    def __init__(self, redis_client: Any, ttl_s: int = 86_400) -> None:
        self.redis = redis_client
        self.ttl = ttl_s

    # -- keys ------------------------------------------------------------
    @staticmethod
    def _cnt_key(payer: str) -> str:
        return f"rl:cnt:{payer}"

    @staticmethod
    def _stat_key(payer: str) -> str:
        return f"rl:ustat:{payer}"

    @staticmethod
    def _dev_key(payer: str) -> str:
        return f"rl:dev:{payer}"

    @staticmethod
    def _indeg_key(payee: str) -> str:
        return f"rl:indeg:{payee}"

    # -- primitives --------------------------------------------------------
    def _window_counts(self, payer: str, ts: float) -> dict[str, float]:
        key = self._cnt_key(payer)
        self.redis.zremrangebyscore(key, 0, ts - _WINDOWS[-1])
        names = {60: "payer_txn_cnt_1m", 300: "payer_txn_cnt_5m", 3600: "payer_txn_cnt_1h"}
        out: dict[str, float] = {}
        for w in _WINDOWS:
            lo = ts - w
            # exclusive of `ts` so the current txn is not counted
            out[names[w]] = float(self.redis.zcount(key, _exclusive(lo), _exclusive(ts)))
        self.redis.expire(key, _WINDOWS[-1] + 60)
        return out

    def _amount_zscore(self, payer: str, amount: float) -> float:
        key = self._stat_key(payer)
        raw = self.redis.hgetall(key)
        n = int(float(raw.get(b"n", raw.get("n", 0)) or 0))
        if n < _MIN_HISTORY:
            self._update_amount_stats(key, amount)
            return 0.0
        total = float(raw.get(b"sum", raw.get("sum", 0.0)))
        total_sq = float(raw.get(b"sumsq", raw.get("sumsq", 0.0)))
        mean = total / n
        var = max(total_sq / n - mean * mean, 0.0)
        std = math.sqrt(var)
        self._update_amount_stats(key, amount)
        return (amount - mean) / std if std > 1e-9 else 0.0

    def _update_amount_stats(self, key: str, amount: float) -> None:
        pipe = self.redis.pipeline()
        pipe.hincrby(key, "n", 1)
        pipe.hincrbyfloat(key, "sum", amount)
        pipe.hincrbyfloat(key, "sumsq", amount * amount)
        pipe.expire(key, self.ttl)
        pipe.execute()

    def _changed(self, key: str, value: str) -> int:
        prev = self.redis.get(key)
        self.redis.setex(key, self.ttl, value)
        if prev is None:
            return 0
        prev_s = prev.decode() if isinstance(prev, bytes) else str(prev)
        return int(prev_s != value)

    def _payee_indegree(self, payee: str, ts: float) -> int:
        """Distinct payers seen by this payee in the last hour (before now)."""
        key = self._indeg_key(payee)
        self.redis.zremrangebyscore(key, 0, ts - 3600)
        return int(self.redis.zcard(key))

    # -- public API ---------------------------------------------------------
    def compute(self, txn: dict[str, Any]) -> dict[str, float]:
        """Compute the model feature dict for one transaction and update state."""
        ts = txn_ts(txn)
        payer, payee = txn["payer_id"], txn["payee_id"]
        amount = float(txn["amount"])

        feats: dict[str, float] = {
            "amount_log": math.log1p(amount),
            "amount_zscore": self._amount_zscore(payer, amount),
            **self._window_counts(payer, ts),
            "is_new_payee": float(bool(txn.get("is_new_payee"))),
            "device_changed": self._changed(self._dev_key(payer), str(txn["device_id"])),
            "geo_changed": self._changed(f"rl:geo:{payer}", str(txn["geo"])),
            "payee_payer_cnt_1h": self._payee_indegree(payee, ts),
            "hour": _hour_of(ts),
            "is_night": float(_hour_of(ts) < 5),
            "channel_idx": float(
                CHANNELS.index(txn["channel"]) if txn.get("channel") in CHANNELS else 0
            ),
        }
        # record this txn in velocity + indegree windows after feature read
        self.redis.zadd(self._cnt_key(payer), {str(txn["txn_id"]): ts})
        self.redis.expire(self._cnt_key(payer), _WINDOWS[-1] + 60)
        self.redis.zadd(self._indeg_key(payee), {payer: ts})
        self.redis.expire(self._indeg_key(payee), 3700)
        return feats


def _exclusive(v: float) -> str:
    return f"({v}"


def _hour_of(ts: float) -> float:
    from datetime import datetime

    return float(datetime.fromtimestamp(ts, tz=UTC).hour)


def feature_vector(feats: dict[str, float]) -> list[float]:
    """Stable-ordered feature list matching FEATURE_NAMES."""
    return [float(feats[name]) for name in FEATURE_NAMES]


def compute_feature_matrix(
    txns: list[dict[str, Any]], redis_client: Any, ttl_s: int = 86_400
) -> list[dict[str, float]]:
    """Replay transactions (time-sorted!) through a fresh FeatureStore."""
    store = FeatureStore(redis_client, ttl_s=ttl_s)
    return [store.compute(t) for t in sorted(txns, key=txn_ts)]
