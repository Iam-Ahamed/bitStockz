"""Health check Pydantic response schemas."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class DependencyStatus(BaseModel):
    """Status of an external infrastructure dependency."""

    healthy: bool
    latency_ms: Optional[float] = None
    detail: Optional[str] = None
    timescaledb_enabled: Optional[bool] = None


class HealthResponse(BaseModel):
    """Unified API health & readiness response."""

    status: str  # ok | degraded
    service: str
    environment: str
    timestamp_utc: datetime
    postgres: DependencyStatus
    redis: DependencyStatus
