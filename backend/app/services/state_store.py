"""Repository interface for shared process state (Postgres primary, JSON dev fallback).

Automation, alerts, MLOps, the decision ledger, portfolio state and recent signals used
to live in JSON files owned by whichever process touched them last, so the API and the
Celery worker could disagree about which signals exist. All of them now read and write
through :class:`StateStore`:

* ``STATE_STORE_BACKEND=json``     (default) file-per-domain, atomic writes, zero deps.
* ``STATE_STORE_BACKEND=postgres`` one ``signal_state`` table, shared by every process.

A Postgres failure degrades to the JSON store instead of failing the request.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Protocol

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import atomic_write_json, get_file_lock, locked_read_json

logger = get_logger(__name__)

_LOCAL_LOCKS: Dict[str, threading.RLock] = {}
_LOCAL_GUARD = threading.Lock()
_ENGINES: Dict[str, Any] = {}


def _local_lock(domain: str) -> threading.RLock:
    with _LOCAL_GUARD:
        lock = _LOCAL_LOCKS.get(domain)
        if lock is None:
            lock = threading.RLock()
            _LOCAL_LOCKS[domain] = lock
        return lock


_RELEASE_LOCK_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


class LockTimeout(TimeoutError):
    """Raised when distributed_lock cannot acquire a Redis lock before timeout."""


def _release_redis_lock(client: Any, key: str, token: str) -> bool:
    """Release a Redis lock only if the stored value matches our ownership token."""
    return bool(client.eval(_RELEASE_LOCK_LUA, 1, key, token))


@contextmanager
def distributed_lock(domain: str, timeout_seconds: float = 5.0) -> Iterator[None]:
    """Token-based cross-process lock for a state domain (Redis SET NX PX + Lua release)."""
    from app.db.redis_client import get_sync_redis_client

    with _local_lock(domain):
        client = get_sync_redis_client()
        key = f"bitstockz:state:lock:{domain}"
        token = secrets.token_hex(16)
        ttl_ms = max(100, int(timeout_seconds * 1000))
        acquired = False
        if client is not None:
            deadline = time.monotonic() + max(0.05, float(timeout_seconds))
            backoff = 0.005
            while True:
                try:
                    acquired = bool(client.set(key, token, nx=True, px=ttl_ms))
                except Exception:
                    acquired = False
                    client = None
                    break
                if acquired:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LockTimeout(
                        f"Timed out after {timeout_seconds:.2f}s acquiring distributed lock '{domain}'."
                    )
                time.sleep(min(backoff, remaining))
                backoff = min(0.05, backoff * 2.0)
        try:
            yield
        finally:
            if client is not None and acquired:
                try:
                    _release_redis_lock(client, key, token)
                except Exception:
                    pass


class StateStore(Protocol):
    """Key/domain-scoped JSON document store."""

    def read(self) -> Optional[Dict[str, Any]]: ...

    def write(self, payload: Dict[str, Any]) -> None: ...


class JsonStateStore:
    """Atomic file-per-domain store (development & single-process fallback)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.domain = self.path.stem
        self.backend = "json"

    def read(self) -> Optional[Dict[str, Any]]:
        data = locked_read_json(self.path)
        return data if isinstance(data, dict) else None

    def write(self, payload: Dict[str, Any]) -> None:
        atomic_write_json(self.path, payload)


class PostgresStateStore:
    """Shared ``signal_state`` table store used by API and workers alike."""

    TABLE = "signal_state"

    def __init__(self, domain: str, sync_url: Optional[str] = None) -> None:
        self.domain = domain
        self.backend = "postgres"
        self._url = sync_url or get_settings().DATABASE_SYNC_URL
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from sqlalchemy import create_engine

            self._engine = _ENGINES.setdefault(
                self._url,
                create_engine(self._url, pool_pre_ping=True, pool_size=3, max_overflow=5),
            )
        return self._engine

    def read(self) -> Optional[Dict[str, Any]]:
        from sqlalchemy import text

        with self._get_engine().connect() as conn:
            row = conn.execute(
                text(f"SELECT payload FROM {self.TABLE} WHERE domain = :domain"),
                {"domain": self.domain},
            ).first()
        if row is None or row[0] is None:
            return None
        payload = row[0]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return payload if isinstance(payload, dict) else None

    def write(self, payload: Dict[str, Any]) -> None:
        from sqlalchemy import text

        serialized = json.dumps(payload, default=str)
        now = datetime.now(timezone.utc)
        engine = self._get_engine()
        dialect = engine.dialect.name
        if dialect == "postgresql":
            sql = text(
                f"INSERT INTO {self.TABLE} (domain, payload, version, updated_at) "
                "VALUES (:domain, :payload, 1, :now) "
                "ON CONFLICT (domain) DO UPDATE SET "
                f"payload = excluded.payload, version = {self.TABLE}.version + 1, updated_at = :now"
            )
        else:
            sql = text(
                f"INSERT INTO {self.TABLE} (domain, payload, version, updated_at) "
                "VALUES (:domain, :payload, 1, :now) "
                "ON CONFLICT (domain) DO UPDATE SET "
                "payload = excluded.payload, version = version + 1, updated_at = :now"
            )
        with engine.begin() as conn:
            conn.execute(sql, {"domain": self.domain, "payload": serialized, "now": now})


class ResilientStateStore:
    """Use Postgres primary; allow JSON fallback only in development."""

    def __init__(self, primary: StateStore, fallback: StateStore) -> None:
        self.primary = primary
        self.fallback = fallback
        self.backend = getattr(primary, "backend", "unknown")

    @staticmethod
    def _is_development() -> bool:
        return (get_settings().APP_ENV or "development").strip().lower() == "development"

    def read(self) -> Optional[Dict[str, Any]]:
        try:
            return self.primary.read()
        except Exception as exc:
            if not self._is_development():
                logger.error("state_read_postgres_failed", domain=self.fallback.domain, error=str(exc))
                raise
            logger.warning("state_read_fallback", domain=self.fallback.domain, error=str(exc))
            return self.fallback.read()

    def write(self, payload: Dict[str, Any]) -> None:
        try:
            with distributed_lock(self.fallback.domain):
                self.primary.write(payload)
            return
        except Exception as exc:
            if not self._is_development():
                logger.error("state_write_postgres_failed", domain=self.fallback.domain, error=str(exc))
                raise
            logger.warning("state_write_fallback", domain=self.fallback.domain, error=str(exc))
        with distributed_lock(self.fallback.domain):
            self.fallback.write(payload)


def get_state_store(domain: str, json_path: Path) -> StateStore:
    """Return the configured store for a state domain."""
    fallback = JsonStateStore(json_path)
    backend = (get_settings().STATE_STORE_BACKEND or "json").strip().lower()
    if backend == "postgres":
        return ResilientStateStore(PostgresStateStore(domain), fallback)
    return fallback


def reset_state_store_caches() -> None:
    """Drop cached sync engines (tests / post-migration)."""
    _ENGINES.clear()
