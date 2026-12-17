"""Per-principal concurrency guard & bounded job queue for expensive endpoints.

Optuna optimization and full walk-forward validation are CPU-bound and previously
unauthenticated; they now run through one admission control point so a single caller
cannot pin every worker, and queued callers are rejected with 429 instead of piling up.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Tuple

from fastapi import HTTPException, status

from app.core.config import get_settings

_SEMAPHORES: Dict[Tuple[str, str], asyncio.Semaphore] = {}
_WAITERS: Dict[Tuple[str, str], int] = {}


def _semaphore(principal: str, name: str, limit: int) -> asyncio.Semaphore:
    key = (principal, name)
    sem = _SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        _SEMAPHORES[key] = sem
    return sem


@asynccontextmanager
async def heavy_job_slot(principal: str, name: str) -> AsyncIterator[None]:
    """Admit a heavy job for a principal, queueing briefly then failing fast with 429."""
    settings = get_settings()
    limit = max(1, int(settings.HEAVY_JOB_PER_USER_CONCURRENCY))
    max_waiters = max(0, int(settings.HEAVY_JOB_MAX_QUEUE_DEPTH))
    key = (principal, name)
    sem = _semaphore(principal, name, limit)

    if sem.locked() and (max_waiters == 0 or _WAITERS.get(key, 0) >= max_waiters):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Job queue for '{name}' is full for this user "
                f"({max_waiters} queued). Retry when an earlier job finishes."
            ),
            headers={"Retry-After": "30"},
        )

    waiting = False
    if sem.locked():
        _WAITERS[key] = _WAITERS.get(key, 0) + 1
        waiting = True

    acquired = False
    try:
        try:
            await asyncio.wait_for(sem.acquire(), timeout=float(settings.HEAVY_JOB_QUEUE_TIMEOUT_SECONDS))
            acquired = True
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Timed out waiting for a '{name}' slot. Retry shortly.",
                headers={"Retry-After": "30"},
            ) from exc
        finally:
            if waiting:
                _WAITERS[key] = max(0, _WAITERS.get(key, 0) - 1)
                waiting = False
        yield
    finally:
        if acquired:
            sem.release()


def reset_heavy_job_limits() -> None:
    """Clear cached semaphores (tests)."""
    _SEMAPHORES.clear()
    _WAITERS.clear()


class ShortTTLCache:
    """Simple in-memory short-TTL cache keyed by full request parameters."""

    def __init__(self, ttl_seconds: float = 15.0, max_entries: int = 256) -> None:
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: Dict[Tuple[Any, ...], Tuple[float, Any]] = {}

    def get(self, key: Tuple[Any, ...]) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: Tuple[Any, ...], value: Any) -> None:
        if len(self._store) >= self._max_entries:
            oldest_key = min(self._store, key=lambda k: self._store[k][0])
            self._store.pop(oldest_key, None)
        self._store[key] = (time.monotonic() + self._ttl, value)

    def clear(self) -> None:
        self._store.clear()


heavy_read_cache = ShortTTLCache(ttl_seconds=15.0, max_entries=256)
