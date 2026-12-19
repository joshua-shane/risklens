"""Prometheus metrics for the decision API (rendered at GET /metrics)."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

DECISIONS = Counter(
    "risklens_decisions_total", "Decisions by outcome", ["decision"], registry=REGISTRY
)
SCORE_HIST = Histogram(
    "risklens_decision_score",
    "Fraud probability distribution",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
    registry=REGISTRY,
)
LATENCY = Histogram(
    "risklens_decision_latency_ms",
    "End-to-end scoring latency in ms",
    buckets=(5, 10, 25, 50, 75, 100, 150, 250, 500, 1000),
    registry=REGISTRY,
)
REQUESTS = Counter(
    "risklens_http_requests_total", "HTTP requests", ["path", "status"], registry=REGISTRY
)
REJECTIONS = Counter(
    "risklens_rejections_total", "Auth/rate-limit rejections", ["reason"], registry=REGISTRY
)
LATEST_LATENCY = Gauge("risklens_last_latency_ms", "Last decision latency (ms)", registry=REGISTRY)


def render() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def observe(outcome: str, score: float, latency_ms: float) -> None:
    """Record one decision across all metrics."""
    DECISIONS.labels(decision=outcome).inc()
    SCORE_HIST.observe(score)
    LATENCY.observe(latency_ms)
    LATEST_LATENCY.set(latency_ms)
