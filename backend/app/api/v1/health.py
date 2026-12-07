"""Health & readiness endpoints verifying PostgreSQL and Redis connectivity."""

import time
from datetime import datetime, timezone

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.db.redis_client import check_redis_health
from app.db.session import check_database_health
from app.schemas.health import DependencyStatus, HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness & dependency health check")
async def health_check() -> JSONResponse:
    """Inspect live PostgreSQL (+TimescaleDB) and Redis health."""
    settings = get_settings()

    t0 = time.perf_counter()
    pg_ok, pg_err, has_timescale = await check_database_health()
    pg_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    redis_ok, redis_err = await check_redis_health()
    redis_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    all_ok = pg_ok and redis_ok
    payload = HealthResponse(
        status="ok" if all_ok else "degraded",
        service=settings.APP_NAME,
        environment=settings.APP_ENV,
        timestamp_utc=datetime.now(timezone.utc),
        postgres=DependencyStatus(
            healthy=pg_ok,
            latency_ms=pg_ms,
            detail=pg_err,
            timescaledb_enabled=has_timescale,
        ),
        redis=DependencyStatus(
            healthy=redis_ok,
            latency_ms=redis_ms,
            detail=redis_err,
        ),
    )
    http_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_code, content=payload.model_dump(mode="json"))
