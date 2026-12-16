"""Multi-engine quantitative stock analysis endpoint."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.concurrency import heavy_job_slot, heavy_read_cache
from app.core.security import require_auth, validate_symbol_input
from app.db.session import get_db
from app.engines.strategies.registry import StrategyRegistry
from app.schemas.signal import HorizonType, StockAnalysisResponse
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/analysis", tags=["Quantitative Analysis"])
_signal_service = get_shared_signal_service()
_strategy_registry = StrategyRegistry()


@router.get("/strategies/catalog")
async def get_strategies_catalog() -> dict:
    """List all registered Scalping, Intraday, Short-Term, Swing & Combination strategies."""
    catalog = _strategy_registry.get_catalog()
    return {
        "total_strategies": sum(len(v) for v in catalog.values()),
        "horizons": catalog,
    }


@router.get("/{symbol}", response_model=StockAnalysisResponse)
async def analyze_symbol(
    symbol: str,
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    timeframe: Optional[str] = Query(None, pattern="^(1m|3m|5m|15m|30m|1h|1d|1wk)$"),
    exchange: str = Query("NSE", pattern="^(NSE|BSE)$"),
    include_backtest: bool = Query(True),
    include_diagnostics: bool = Query(False),
    db: AsyncSession = Depends(get_db),
    principal: str = Depends(require_auth),
) -> StockAnalysisResponse:
    """Run Technical, Price Action, SMC, ICT, MTF, ML (SHAP), Risk, and Backtest engines."""
    clean_sym = validate_symbol_input(symbol)
    cache_key = ("analysis_get", clean_sym, horizon, timeframe, exchange, include_backtest, include_diagnostics)
    cached = heavy_read_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        async with heavy_job_slot(principal, "analysis_get"):
            result = await _signal_service.analyze_stock(
                db=db,
                symbol=clean_sym,
                horizon=horizon,
                timeframe=timeframe,
                exchange=exchange,
                include_backtest=include_backtest,
                include_diagnostics=include_diagnostics,
                persist_signal=True,
            )
            heavy_read_cache.set(cache_key, result)
            return result
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
