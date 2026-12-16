from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.v1.auth import TokenIssueRequest, issue_access_token
from app.core.config import Settings, get_settings
from app.core.security import create_access_token, verify_ws_credentials


def _make_request(host: str):
    return SimpleNamespace(client=SimpleNamespace(host=host))


def _make_ws(headers: dict | None = None, query_params: dict | None = None):
    return SimpleNamespace(
        headers=headers or {},
        query_params=query_params or {},
    )


@pytest.mark.asyncio
async def test_dev_token_refused_outside_localhost(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    get_settings.cache_clear()

    with pytest.raises(HTTPException) as exc:
        await issue_access_token(TokenIssueRequest(), _make_request("203.0.113.10"))
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_dev_token_refused_in_non_development_env(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    get_settings.cache_clear()

    with pytest.raises(HTTPException) as exc:
        await issue_access_token(TokenIssueRequest(), _make_request("127.0.0.1"))
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_dev_token_allowed_on_localhost_in_development(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    get_settings.cache_clear()

    resp = await issue_access_token(TokenIssueRequest(), _make_request("127.0.0.1"))
    assert resp["token_type"] == "bearer"
    assert resp["access_token"]


def test_ws_auth_prefers_header_and_blocks_query_token_by_default(monkeypatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("WS_ALLOW_QUERY_TOKEN", "false")
    get_settings.cache_clear()

    token = create_access_token("ws-user")

    assert verify_ws_credentials(_make_ws(headers={"authorization": f"Bearer {token}"})) is True
    assert verify_ws_credentials(_make_ws(query_params={"token": token})) is False


def test_ws_auth_allows_query_token_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("WS_ALLOW_QUERY_TOKEN", "true")
    get_settings.cache_clear()

    token = create_access_token("ws-user")
    assert verify_ws_credentials(_make_ws(query_params={"token": token})) is True
