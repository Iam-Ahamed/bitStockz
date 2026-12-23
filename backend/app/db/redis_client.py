"""Redis async client wrapper with health checks and non-blocking failure cooldown."""

import threading
import time
from typing import Optional

import redis
import redis.asyncio as aioredis

from app.core.config import get_settings

settings = get_settings()

_redis_client: Optional[aioredis.Redis] = None
_redis_backoff_until: float = 0.0
_sync_redis_client: Optional[redis.Redis] = None
_sync_redis_lock = threading.Lock()


def get_sync_redis_client() -> Optional[redis.Redis]:
    """Return singleton sync Redis client with connection pooling, or None if unavailable."""
    global _sync_redis_client
    if is_redis_backoff_active():
        return None
    with _sync_redis_lock:
        if _sync_redis_client is None:
            _sync_redis_client = redis.Redis.from_url(
                get_settings().REDIS_URL,
                socket_connect_timeout=0.75,
                socket_timeout=1.0,
            )
        client = _sync_redis_client
    try:
        if client.ping():
            clear_redis_backoff()
            return client
    except Exception:
        mark_redis_unavailable()
    return None


def close_sync_redis_client() -> None:
    """Close sync Redis connection pool on shutdown."""
    global _sync_redis_client
    with _sync_redis_lock:
        if _sync_redis_client is not None:
            try:
                _sync_redis_client.close()
            finally:
                _sync_redis_client = None


def get_redis_client() -> aioredis.Redis:
    """Return singleton async Redis client."""
    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=0.75,
            socket_timeout=0.75,
        )
    return _redis_client


def is_redis_backoff_active() -> bool:
    """Return True if a recent Redis failure tripped the short cooldown window."""
    return time.monotonic() < _redis_backoff_until


def mark_redis_unavailable(cooldown_seconds: float = 15.0) -> None:
    """Temporarily short-circuit non-critical Redis calls to keep API sub-millisecond."""
    global _redis_backoff_until
    _redis_backoff_until = time.monotonic() + cooldown_seconds


def clear_redis_backoff() -> None:
    """Clear backoff cooldown once Redis responds."""
    global _redis_backoff_until
    _redis_backoff_until = 0.0


async def get_ready_redis_client() -> Optional[aioredis.Redis]:
    """Return Redis client only if healthy or not currently in backoff cooldown."""
    if is_redis_backoff_active():
        return None
    try:
        client = get_redis_client()
        pong = await client.ping()
        if pong:
            clear_redis_backoff()
            return client
    except Exception:
        mark_redis_unavailable()
    return None


async def close_redis_client() -> None:
    """Close Redis connection pool on shutdown."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None


async def check_redis_health() -> tuple[bool, Optional[str]]:
    """Verify Redis connectivity with PING."""
    try:
        client = get_redis_client()
        pong = await client.ping()
        if pong:
            clear_redis_backoff()
        return bool(pong), None
    except Exception as exc:
        mark_redis_unavailable()
        detail = str(exc) if settings.DEBUG else "Redis unavailable"
        return False, detail
