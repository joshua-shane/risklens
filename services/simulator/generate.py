"""Simulator entrypoint: emit transactions to CSV, stdout, or a Redis stream.

Usage:
    python -m services.simulator.generate --rows 50000 --out txns.csv
    python -m services.simulator.generate --rows 50000 --stream
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import redis

from ml.data.simulator import TransactionSimulator


def to_csv(rows: list[dict[str, Any]], path: str) -> None:
    """Write transaction dicts to a CSV file."""
    import pandas as pd

    pd.DataFrame(rows).to_csv(path, index=False)


def publish_stream(rows: list[dict[str, Any]], url: str, stream: str = "risklens:txns") -> int:
    """Push transactions to a Redis stream in timestamp order; returns count."""
    client = redis.Redis.from_url(url)
    for row in rows:
        client.xadd(stream, {"payload": json.dumps(row)}, maxlen=100_000, approximate=True)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI: generate synthetic transactions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fraud-rate", type=float, default=0.01)
    parser.add_argument("--out", type=str, default=None, help="CSV output path")
    parser.add_argument("--stream", action="store_true", help="publish to Redis stream")
    parser.add_argument("--redis-url", default="redis://localhost:6379/0")
    parser.add_argument("--rate", type=float, default=0.0, help="txns/sec pace for --stream")
    args = parser.parse_args(argv)

    rows = TransactionSimulator(seed=args.seed, fraud_rate=args.fraud_rate).generate(args.rows)
    if args.out:
        to_csv(rows, args.out)
        print(f"wrote {len(rows)} rows to {args.out}")
    elif args.stream:
        if args.rate > 0:
            client = redis.Redis.from_url(args.redis_url)
            for row in rows:
                client.xadd("risklens:txns", {"payload": json.dumps(row)})
                time.sleep(1.0 / args.rate)
            print(f"published {len(rows)} rows")
        else:
            print(f"published {publish_stream(rows, args.redis_url)} rows")
    else:
        for row in rows:
            sys.stdout.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
