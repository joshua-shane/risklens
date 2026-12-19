"""Shared pytest fixtures: local package import + fakeredis client."""

from __future__ import annotations

import sys
from pathlib import Path

import fakeredis
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def redis_client() -> fakeredis.FakeStrictRedis:
    """In-memory Redis stand-in with byte values, matching redis-py API."""
    return fakeredis.FakeStrictRedis(decode_responses=False)
