import asyncio

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from app.core.concurrency import ShortTTLCache, heavy_job_slot, reset_heavy_job_limits
from app.core.config import get_settings
from app.core.rate_limit import HEAVY_PATH_FRAGMENTS
from app.main import app


def test_heavy_path_fragments_include_expensive_reads() -> None:
    assert "/screener" in HEAVY_PATH_FRAGMENTS
    assert "/analysis/" in HEAVY_PATH_FRAGMENTS
    assert "/signals/generate/" in HEAVY_PATH_FRAGMENTS


@pytest.mark.asyncio
async def test_unauthenticated_heavy_reads_rejected_when_auth_enabled(monkeypatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    get_settings.cache_clear()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for path in ("/api/v1/screener", "/api/v1/analysis/RELIANCE", "/api/v1/signals/generate/RELIANCE"):
            resp = await client.get(path)
            assert resp.status_code == 401


@pytest.mark.asyncio
async def test_heavy_rate_limit_triggers_with_retry_after(monkeypatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_HEAVY_PER_MINUTE", "1")
    get_settings.cache_clear()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        first = await client.get("/api/v1/analysis/strategies/catalog")
        assert first.status_code == 200
        second = await client.get("/api/v1/analysis/strategies/catalog")
        assert second.status_code == 429
        assert "Retry-After" in second.headers


@pytest.mark.asyncio
async def test_concurrent_heavy_requests_admission_controlled(monkeypatch) -> None:
    monkeypatch.setenv("HEAVY_JOB_PER_USER_CONCURRENCY", "1")
    monkeypatch.setenv("HEAVY_JOB_MAX_QUEUE_DEPTH", "0")
    get_settings.cache_clear()
    reset_heavy_job_limits()

    async def hold_slot() -> None:
        async with heavy_job_slot("user-1", "analysis_get"):
            await asyncio.sleep(0.1)

    task = asyncio.create_task(hold_slot())
    await asyncio.sleep(0.01)

    with pytest.raises(HTTPException) as exc:
        async with heavy_job_slot("user-1", "analysis_get"):
            pass
    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"] == "30"
    await task


def test_short_ttl_cache_keys_on_all_params() -> None:
    cache = ShortTTLCache(ttl_seconds=15.0)
    cache.set(("analysis_get", "RELIANCE", "1d"), {"price": 100})
    assert cache.get(("analysis_get", "RELIANCE", "1d")) == {"price": 100}
    assert cache.get(("analysis_get", "RELIANCE", "1h")) is None
