import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_cors_origins_accept_comma_separated_environment_value(monkeypatch) -> None:
    monkeypatch.setenv(
        "BACKEND_CORS_ORIGINS",
        "http://localhost:3000, http://127.0.0.1:3000",
    )

    settings = Settings(_env_file=None)

    assert settings.BACKEND_CORS_ORIGINS == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def _prod_env(monkeypatch, **overrides) -> None:
    defaults = {
        "APP_ENV": "production",
        "DEBUG": "false",
        "AUTH_ENABLED": "true",
        "SECRET_KEY": "s" * 32,
        "API_AUTH_KEY": "k" * 32,
        "ADMIN_PASSWORD": "p" * 16,
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        monkeypatch.setenv(key, val)


def test_production_settings_valid_succeeds(monkeypatch) -> None:
    _prod_env(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.APP_ENV == "production"
    assert settings.WS_ALLOW_QUERY_TOKEN is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("DEBUG", "true"),
        ("AUTH_ENABLED", "false"),
        ("SECRET_KEY", "dev-insecure-secret-change-in-production"),
        ("SECRET_KEY", "short"),
        ("API_AUTH_KEY", ""),
        ("API_AUTH_KEY", "short"),
        ("ADMIN_PASSWORD", ""),
        ("ADMIN_PASSWORD", "password"),
        ("ADMIN_PASSWORD", "short"),
    ],
)
def test_production_settings_fail_with_weak_or_insecure_values(monkeypatch, field, value) -> None:
    _prod_env(monkeypatch, **{field: value})
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_cors_origins_accept_json_environment_value(monkeypatch) -> None:
    monkeypatch.setenv(
        "BACKEND_CORS_ORIGINS",
        '["http://localhost:3000", "http://127.0.0.1:3000"]',
    )

    settings = Settings(_env_file=None)

    assert settings.BACKEND_CORS_ORIGINS == [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def _prod_env(monkeypatch, **overrides) -> None:
    defaults = {
        "APP_ENV": "production",
        "DEBUG": "false",
        "AUTH_ENABLED": "true",
        "SECRET_KEY": "s" * 32,
        "API_AUTH_KEY": "k" * 32,
        "ADMIN_PASSWORD": "p" * 16,
    }
    defaults.update(overrides)
    for key, val in defaults.items():
        monkeypatch.setenv(key, val)


def test_production_settings_valid_succeeds(monkeypatch) -> None:
    _prod_env(monkeypatch)
    settings = Settings(_env_file=None)
    assert settings.APP_ENV == "production"
    assert settings.WS_ALLOW_QUERY_TOKEN is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("DEBUG", "true"),
        ("AUTH_ENABLED", "false"),
        ("SECRET_KEY", "dev-insecure-secret-change-in-production"),
        ("SECRET_KEY", "short"),
        ("API_AUTH_KEY", ""),
        ("API_AUTH_KEY", "short"),
        ("ADMIN_PASSWORD", ""),
        ("ADMIN_PASSWORD", "password"),
        ("ADMIN_PASSWORD", "short"),
    ],
)
def test_production_settings_fail_with_weak_or_insecure_values(monkeypatch, field, value) -> None:
    _prod_env(monkeypatch, **{field: value})
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
