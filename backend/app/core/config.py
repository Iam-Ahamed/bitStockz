"""Application configuration powered by Pydantic Settings."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed environment-driven settings for bitStockz."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "bitStockz Quant Intelligence"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    SECRET_KEY: str = "dev-insecure-secret-change-in-production"

    # Security, Authentication & Rate Limiting
    AUTH_ENABLED: bool = False
    API_AUTH_KEY: str = ""
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = ""
    AUTH_TOKEN_TTL_HOURS: int = 24
    ALLOW_PRIVATE_WEBHOOKS: bool = False
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PER_MINUTE: int = 240
    RATE_LIMIT_HEAVY_PER_MINUTE: int = 30
    WS_MAX_CONNECTIONS: int = 100
    REQUIRE_DB_PERSISTENCE: bool = False

    BACKEND_CORS_ORIGINS: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "bitstockz"
    POSTGRES_USER: str = "bitstockz_app"
    POSTGRES_PASSWORD: str = ""
    DATABASE_URL: str = "postgresql+asyncpg://bitstockz_app@localhost:5432/bitstockz"
    DATABASE_SYNC_URL: str = "postgresql+psycopg2://bitstockz_app@localhost:5432/bitstockz"

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str = ""
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    DEFAULT_MARKET: str = "NSE"
    MARKET_TIMEZONE: str = "Asia/Kolkata"
    DEFAULT_CAPITAL_INR: float = 1_000_000.0
    MAX_RISK_PER_TRADE_PCT: float = 1.0
    MIN_RISK_REWARD_RATIO: float = 1.5
    TARGET_SHORT_TERM_RETURN_MIN_PCT: float = 2.0
    TARGET_SHORT_TERM_RETURN_MAX_PCT: float = 3.0
    ENABLE_DELAYED_FALLBACK: bool = True
    STALE_INTRADAY_THRESHOLD_SECONDS: int = 300
    STALE_DAILY_THRESHOLD_HOURS: int = 96
    CACHE_OVERVIEW_TTL_SECONDS: int = 60
    CACHE_QUOTE_TTL_SECONDS: int = 60

    # Optional licensed Indian broker data providers
    KITE_API_KEY: str = ""
    KITE_ACCESS_TOKEN: str = ""
    UPSTOX_ACCESS_TOKEN: str = ""
    ANGEL_API_KEY: str = ""
    ANGEL_ACCESS_TOKEN: str = ""
    DHAN_CLIENT_ID: str = ""
    DHAN_ACCESS_TOKEN: str = ""
    UDIFF_BHAVCOPY_DIR: str = ""

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | List[str]) -> List[str]:
        if isinstance(value, str):
            if value.lstrip().startswith("["):
                return json.loads(value)
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Enforce non-default secret hygiene when APP_ENV == production."""
        if self.APP_ENV.lower() == "production":
            insecure_markers = {"", "dev-insecure-secret-change-in-production", "CHANGE_ME_USE_OPENSSL_RAND_HEX_32"}
            if self.SECRET_KEY in insecure_markers or len(self.SECRET_KEY) < 24:
                raise ValueError("SECRET_KEY must be set to a strong >=24-char secret in production.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
