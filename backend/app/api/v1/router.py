"""API v1 root router aggregating domain routers."""

from fastapi import APIRouter

from app.api.v1 import analysis, auth, dashboard, health, market, ml, monitoring, performance, portfolio, research, screener, signals

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(dashboard.router)
api_router.include_router(market.router)
api_router.include_router(analysis.router)
api_router.include_router(signals.router)
api_router.include_router(screener.router)
api_router.include_router(portfolio.router)
api_router.include_router(performance.router)
api_router.include_router(monitoring.router)
api_router.include_router(ml.router)
api_router.include_router(research.router)
