"""FastAPI application entry point for bitStockz Quant Intelligence."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.api.ws import router as ws_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import SlidingWindowLimiterMiddleware
from app.db.redis_client import close_redis_client
from app.db.session import async_engine
from app.services.automation_service import get_shared_automation_service

APP_VERSION = "0.2.0"

settings = get_settings()
configure_logging(debug=settings.DEBUG)
logger = get_logger(__name__)


def inprocess_scheduler_enabled() -> bool:
    """True only when explicitly opted in; Celery beat owns scans in production."""
    return settings.SCHEDULER_MODE == "inprocess"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the in-process scheduler only when configured, and tear down DB/Redis cleanly."""
    logger.info(
        "bitstockz_startup",
        env=settings.APP_ENV,
        market=settings.DEFAULT_MARKET,
        scheduler_mode=settings.SCHEDULER_MODE,
    )
    auto_svc = get_shared_automation_service()
    if inprocess_scheduler_enabled():
        logger.warning("inprocess_scheduler_active", note="Celery beat must NOT run scans simultaneously")
        auto_svc.start_background_loop()
    yield
    if inprocess_scheduler_enabled():
        await auto_svc.stop_background_loop()
    await close_redis_client()
    await async_engine.dispose()
    logger.info("bitstockz_shutdown")


app = FastAPI(
    title=settings.APP_NAME,
    version=APP_VERSION,
    description="AI-Powered Indian Stock Market Intelligence & Explainable Trading Signals Platform",
    lifespan=lifespan,
)

app.add_middleware(SlidingWindowLimiterMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response

app.include_router(api_router, prefix=settings.API_V1_PREFIX)
app.include_router(ws_router)


@app.get("/", tags=["Root"])
async def root() -> dict:
    """Service metadata root endpoint."""
    return {
        "service": settings.APP_NAME,
        "version": APP_VERSION,
        "scheduler_mode": settings.SCHEDULER_MODE,
        "docs_url": "/docs",
        "health_url": f"{settings.API_V1_PREFIX}/health",
    }
