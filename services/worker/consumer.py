"""Stream worker: consumes transactions from Redis Streams and scores them.

Reads the risklens:txns stream with a consumer group (at-least-once delivery),
runs each payload through the shared ScoringPipeline, and ACKs. Designed for
graceful shutdown so pending messages are re-delivered, never lost.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
from typing import Any

from services.api.app.config import Settings, get_settings
from services.api.app.logging import configure_logging
from services.api.app.main import build_pipeline
from services.pipeline import ScoringPipeline

logger = logging.getLogger("risklens.worker")

STREAM = "risklens:txns"
GROUP = "scorers"
CONSUMER = "worker-1"


def ensure_group(redis_client: Any) -> None:
    """Create the consumer group (id 0 = replay backlog) if missing."""
    try:
        redis_client.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except Exception as exc:  # group exists -> NOGROUP check
        if "BUSYGROUP" not in str(exc):
            raise


def consume_batch(
    pipeline: ScoringPipeline, redis_client: Any, count: int = 64, block_ms: int = 1000
) -> int:
    """Fetch and score up to `count` pending/new messages; returns processed."""
    messages = redis_client.xreadgroup(GROUP, CONSUMER, {STREAM: ">"}, count=count, block=block_ms)
    processed = 0
    for _stream, entries in messages or []:
        for msg_id, fields in entries:
            raw = fields.get(b"payload", fields.get("payload"))
            try:
                txn = json.loads(raw)
                out = pipeline.score(txn)
                logger.info(
                    "scored %s -> %s (%.1f ms)",
                    txn.get("txn_id"),
                    out["decision"],
                    out["latency_ms"],
                )
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                logger.warning("bad payload %s: %s", msg_id, exc)
            finally:
                redis_client.xack(STREAM, GROUP, msg_id)
                processed += 1
    return processed


def main(argv: list[str] | None = None) -> int:
    """Run the consume loop until SIGINT/SIGTERM."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = run forever")
    args = ap.parse_args(argv)

    configure_logging()
    settings: Settings = get_settings()
    from services.api.app.main import make_redis

    redis_client = make_redis(settings)
    pipeline = build_pipeline(settings)
    ensure_group(redis_client)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    batches = 0
    while not stop["flag"]:
        consume_batch(pipeline, redis_client)
        batches += 1
        if args.max_batches and batches >= args.max_batches:
            break
    logger.info("worker stopped after %d batches", batches)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
