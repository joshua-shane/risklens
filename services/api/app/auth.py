"""API-key authentication (X-API-Key header) and token-bucket rate limiting."""

from __future__ import annotations

import threading
import time

from fastapi import Header, HTTPException, Request


async def require_api_key(request: Request, x_api_key: str = Header(default="")) -> str:
    """Reject requests without a valid key from RISKLENS_API_KEYS."""
    keys: set[str] = request.app.state.settings.api_key_set
    if not x_api_key or x_api_key not in keys:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")
    request.state.api_key = x_api_key
    return x_api_key


class TokenBucket:
    """Per-key token bucket: sustained `rate` tokens/sec with `burst` capacity."""

    def __init__(self, rate: float, burst: float) -> None:
        self.rate = rate
        self.burst = burst
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        """Take one token for `key`; False when the bucket is empty."""
        now = now if now is not None else time.monotonic()
        with self._lock:
            tokens, ts = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - ts) * self.rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True


async def enforce_rate_limit(request: Request) -> None:
    """Run after auth: 429 when the caller's bucket is exhausted."""
    limiter: TokenBucket = request.app.state.limiter
    if not limiter.allow(getattr(request.state, "api_key", "anon")):
        raise HTTPException(status_code=429, detail="rate limit exceeded")
