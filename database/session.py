"""Database engine, session management, and audit helper."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import AuditLog, Base
from sentinelpay_core.config import get_settings

_engines: dict[str, Engine] = {}
_session_factories: dict[str, sessionmaker[Session]] = {}


def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    if url not in _engines:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args, future=True)
        if url.startswith("sqlite"):
            @event.listens_for(engine, "connect")
            def _set_sqlite_pragma(dbapi_conn: Any, _record: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.close()
        _engines[url] = engine
    return _engines[url]


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    url = database_url or get_settings().database_url
    if url not in _session_factories:
        _session_factories[url] = sessionmaker(
            bind=get_engine(url), autoflush=False, autocommit=False, expire_on_commit=False
        )
    return _session_factories[url]


def init_db(database_url: str | None = None) -> None:
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)


def dispose_engine(database_url: str | None = None) -> None:
    url = database_url or get_settings().database_url
    _session_factories.pop(url, None)
    engine = _engines.pop(url, None)
    if engine is not None:
        engine.dispose()


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope(database_url: str | None = None) -> Generator[Session, None, None]:
    session = get_session_factory(database_url)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def record_audit_event(
    session: Session,
    *,
    actor: str,
    action: str,
    resource: str,
    actor_role: str = "system",
    details: dict[str, Any] | None = None,
) -> AuditLog:
    entry = AuditLog(
        audit_id=f"aud-{uuid.uuid4().hex[:12]}",
        actor=actor,
        actor_role=actor_role,
        action=action,
        resource=resource,
        details=details or {},
    )
    session.add(entry)
    return entry
