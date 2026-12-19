"""Shared SQLAlchemy models: decisions, audit log, checkpoints, analyst labels.

Works against Postgres in deployment and SQLite in tests (JSON columns keep
portability). Engine/session helpers read DATABASE_URL from the environment.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Index, Integer, String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all RiskLens tables."""


class Decision(Base):
    """One scored payment decision."""

    __tablename__ = "decisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    txn_id: Mapped[str] = mapped_column(String(64), index=True)
    payer_id: Mapped[str] = mapped_column(String(64), index=True)
    payee_id: Mapped[str] = mapped_column(String(64), index=True)
    amount: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(8), index=True)
    rule: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    features: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    model_version: Mapped[str] = mapped_column(String(32), default="dev")
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)
    audit_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    __table_args__ = (Index("ix_decisions_score_created", "score", "created_at"),)


class AuditEntry(Base):
    """Append-only Merkle leaf: one row per decision."""

    __tablename__ = "audit_log"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(String(64), index=True)
    leaf_hash: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditCheckpoint(Base):
    """Merkle root over a contiguous seq range of audit entries."""

    __tablename__ = "audit_checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    start_seq: Mapped[int] = mapped_column(Integer)
    end_seq: Mapped[int] = mapped_column(Integer)
    root: Mapped[str] = mapped_column(String(64))
    size_hash: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AnalystAction(Base):
    """Analyst feedback label used by the dashboard and retraining loop."""

    __tablename__ = "analyst_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(String(64), index=True)
    label: Mapped[str] = mapped_column(String(24))  # confirmed_fraud | false_positive
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor: Mapped[str] = mapped_column(String(64), default="analyst")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def engine_from_url(url: str | None = None, **kw: Any) -> Engine:
    """Create an engine; defaults to DATABASE_URL env (sqlite fallback for dev)."""
    url = url or os.environ.get("DATABASE_URL", "sqlite:///risklens.db")
    if url.startswith("sqlite"):
        kw.setdefault("connect_args", {"check_same_thread": False})
        if "mode=memory" in url:
            # shared-cache in-memory DB (benchmark mode); real concurrency
            # comes from multiple pooled connections, not one shared handle
            kw["connect_args"]["uri"] = True
        engine = create_engine(url, pool_pre_ping=False, **kw)
        from sqlalchemy import event

        @event.listens_for(engine, "connect")
        def _pragmas(
            dbapi_conn, _record
        ):  # WAL + NORMAL: concurrent readers, fewer fsyncs (dev only)
            dbapi_conn.isolation_level = None  # we manage BEGIN ourselves (SQLAlchemy recipe)
            dbapi_conn.execute("PRAGMA journal_mode=WAL")
            dbapi_conn.execute("PRAGMA synchronous=NORMAL")
            dbapi_conn.execute("PRAGMA busy_timeout=5000")

        @event.listens_for(engine, "begin")
        def _begin_immediate(
            conn,
        ) -> None:  # take the write lock up front; avoids upgrade deadlocks
            conn.exec_driver_sql("BEGIN IMMEDIATE")

        return engine
    return create_engine(url, pool_pre_ping=True, **kw)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Transaction helper: commits on success, rolls back on error."""
    session = Session(engine)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine) -> None:
    """Create all tables (use Alembic migrations in production)."""
    Base.metadata.create_all(engine)
