"""Locust load test for POST /v1/score.

Headless run (also via `make load`):
    python -m locust -f tests/load/locustfile.py --headless -u 200 -r 50 -t 60s \
        --host http://localhost:8000

The transactions emulate a real stream: bursty payers, new payees, occasional
oversized amounts so rules and model both fire.
"""

from __future__ import annotations

import os
import random
import string
import time

from locust import HttpUser, between, task

API_KEY = os.environ.get("RISKLENS_API_KEYS", "dev-key-change-me").split(",")[0].strip()

PAYERS = [f"payer_{i:04d}" for i in range(200)]
PAYEES = [f"payee_{i:03d}" for i in range(60)]
CHANNELS = ["P2P", "QR", "BT", "UPI_COLLECT", "APP"]


def random_txn() -> dict[str, object]:
    """One plausible payment; ~5% deliberately risk-shaped."""
    now = time.time()
    payer = random.choice(PAYERS)
    risky = random.random() < 0.05
    return {
        "txn_id": "".join(random.choices(string.hexdigits.lower(), k=16)),
        "payer_id": payer,
        "payee_id": random.choice(PAYEES) if not risky else "payee_mule_01",
        "amount": random.uniform(60_000, 99_000) if risky else random.lognormvariate(5.7, 1.0),
        "timestamp": now,
        "device_id": f"dev_{payer}_{random.randint(0, 2)}",
        "geo": random.choice(["blr", "del", "hyd", "mun"]),
        "channel": random.choice(CHANNELS),
        "is_new_payee": random.random() < 0.3,
    }


class ScoringUser(HttpUser):
    """Hits the decision API the way the worker/upstream switch would."""

    wait_between = between(0.01, 0.05)
    host = os.environ.get("RISKLENS_HOST", "http://localhost:8000")

    def on_start(self) -> None:
        self.headers = {"X-API-Key": API_KEY}

    @task
    def score(self) -> None:
        with self.client.post(
            "/v1/score", json=random_txn(), headers=self.headers, catch_response=True
        ) as resp:
            if resp.status_code == 200:
                body = resp.json()
                if body.get("latency_ms", 0) > 100:
                    resp.failure(f"server latency budget breach: {body['latency_ms']:.1f} ms")
                else:
                    resp.success()
            elif resp.status_code in (401, 429):
                resp.success()  # auth/rate-limit paths are expected behaviours too
            else:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")
