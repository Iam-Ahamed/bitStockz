"""Async and sync SQLAlchemy engine, session factories, and fast availability probe."""

import time
from collections.abc import AsyncGenerator
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import get_settings

settings = get_settings()

async_engine: AsyncEngine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    connect_args={"timeout": 2},
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


def create_worker_session_factory() -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create a NullPool async engine + session factory bound to the caller's event loop."""
    engine = create_async_engine(
        settings.DATABASE_URL,
        echo=False,
        poolclass=NullPool,
        connect_args={"timeout": 2},
    )
    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    return engine, factory

_db_backoff_until: float = 0.0


def is_db_backoff_active() -> bool:
    """Return True when PostgreSQL recently failed so degraded fallback skips blocking connects."""
    return time.monotonic() < _db_backoff_until


def mark_db_unavailable(cooldown_seconds: float = 15.0) -> None:
    """Trip short DB cooldown window after connection failure."""
    global _db_backoff_until
    _db_backoff_until = time.monotonic() + cooldown_seconds


def clear_db_backoff() -> None:
    """Clear DB cooldown after a successful query."""
    global _db_backoff_until
    _db_backoff_until = 0.0


async def try_get_db_session() -> Optional[AsyncSession]:
    """Open an AsyncSession if DB is available (fast fail under cooldown)."""
    if is_db_backoff_active():
        return None
    session = AsyncSessionLocal()
    try:
        await session.execute(text("SELECT 1"))
        clear_db_backoff()
        return session
    except Exception:
        await session.close()
        mark_db_unavailable()
        return None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session per request."""
    async with AsyncSessionLocal() as session:
        yield session


async def check_database_health() -> tuple[bool, Optional[str], bool]:
    """Verify PostgreSQL connectivity and detect TimescaleDB availability."""
    try:
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            ext_result = await conn.execute(
                text("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'timescaledb')")
            )
            has_timescaledb = bool(ext_result.scalar())
        clear_db_backoff()
        return True, None, has_timescaledb
    except Exception as exc:
        mark_db_unavailable()
        detail = str(exc) if settings.DEBUG else "PostgreSQL connection failed"
        return False, detail, False
