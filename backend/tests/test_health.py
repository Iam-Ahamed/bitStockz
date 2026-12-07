"""API health check contract test using FastAPI TestClient."""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_ok_when_dependencies_healthy() -> None:
    with (
        patch("app.api.v1.health.check_database_health", new=AsyncMock(return_value=(True, None, False))),
        patch("app.api.v1.health.check_redis_health", new=AsyncMock(return_value=(True, None))),
    ):
        client = TestClient(app)
        resp = client.get("/api/v1/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["postgres"]["healthy"] is True
    assert body["redis"]["healthy"] is True


def test_health_endpoint_degraded_returns_503() -> None:
    with (
        patch("app.api.v1.health.check_database_health", new=AsyncMock(return_value=(False, "conn refused", False))),
        patch("app.api.v1.health.check_redis_health", new=AsyncMock(return_value=(True, None))),
    ):
        client = TestClient(app)
        resp = client.get("/api/v1/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["postgres"]["healthy"] is False
