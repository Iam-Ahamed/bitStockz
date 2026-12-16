"""Stock screener endpoints: 16 categories, custom watchlists, multi-filters & duplicate tracker."""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Request

from app.core.concurrency import heavy_job_slot, heavy_read_cache
from app.core.security import require_auth
from app.engines.screener.categories import ScreenerCategory
from app.schemas.screener import ScreenerResponse, ScreenerScanRequest
from app.schemas.signal import HorizonType, SignalAction
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/screener", tags=["Stock Screener"])
_signal_service = get_shared_signal_service()


@router.get("/categories")
async def list_screener_categories() -> List[dict]:
    """List all 16 supported intelligent screener categories."""
    return [{"id": c.value, "label": c.value.replace("_", " ").title()} for c in ScreenerCategory]


@router.get("/tracked-signals")
async def list_tracked_signals() -> List[dict]:
    """Inspect active, expired & invalidated signals tracked by Signal Duplicate Control."""
    return [
        {
            "signal_id": s.signal_id,
            "symbol": s.symbol,
            "exchange": s.exchange,
            "strategy_name": s.strategy_name,
            "direction": s.direction,
            "horizon": s.horizon,
            "status": s.status,
            "entry_price": s.entry_price,
            "stop_loss": s.stop_loss,
            "invalidation_condition": s.invalidation_condition,
            "created_at": s.created_at.isoformat(),
            "last_updated": s.last_updated.isoformat(),
            "expires_at": s.expires_at.isoformat(),
        }
        for s in _signal_service.duplicate_controller.list_tracked()
    ]


@router.get("", response_model=ScreenerResponse)
async def scan_stocks(
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    universe: str = Query("NIFTY50"),
    category: Optional[str] = Query(None),
    action: Optional[SignalAction] = Query(None),
    sector: Optional[str] = Query(None),
    market_cap: Optional[str] = Query(None),
    strategy: Optional[str] = Query(None),
    holding_period: Optional[str] = Query(None),
    regime: Optional[str] = Query(None),
    min_expected_return: Optional[float] = Query(None),
    min_rr: Optional[float] = Query(None),
    min_reliability: Optional[float] = Query(None),
    min_rel_volume: Optional[float] = Query(None),
    preset: Optional[str] = Query(None),
    limit: int = Query(12, ge=1, le=25),
    principal: str = Depends(require_auth),
) -> ScreenerResponse:
    """Automatically scan eligible Indian equities and rank risk-adjusted opportunities."""
    cache_key = (
        "screener_get",
        horizon,
        universe,
        category,
        action,
        sector,
        market_cap,
        strategy,
        holding_period,
        regime,
        min_expected_return,
        min_rr,
        min_reliability,
        min_rel_volume,
        preset,
        limit,
    )
    cached = heavy_read_cache.get(cache_key)
    if cached is not None:
        return cached
    async with heavy_job_slot(principal, "screener_get"):
        result = await _signal_service.run_screener(
            horizon=horizon,
            universe=universe,
            category_filter=category,
            action_filter=action,
            sector_filter=sector,
            market_cap_filter=market_cap,
            strategy_filter=strategy,
            holding_period_filter=holding_period,
            regime_filter=regime,
            min_expected_return=min_expected_return,
            min_rr=min_rr,
            min_reliability=min_reliability,
            min_rel_volume=min_rel_volume,
            preset=preset,
            limit=limit,
        )
        heavy_read_cache.set(cache_key, result)
        return result


@router.post("/scan", response_model=ScreenerResponse, dependencies=[Depends(require_auth)])
async def scan_custom_universe(req: ScreenerScanRequest, request: Request) -> ScreenerResponse:
    """Scan a custom watchlist/preset universe (authenticated, per-user concurrency capped)."""
    principal = getattr(request.state, "principal", "dev-anonymous")
    async with heavy_job_slot(principal, "screener_scan"):
        return await _signal_service.run_screener(
            horizon=req.horizon,
            universe=req.universe,
            custom_symbols=req.custom_symbols,
            category_filter=req.category,
            action_filter=req.action,
            sector_filter=req.sector,
            market_cap_filter=req.market_cap,
            strategy_filter=req.strategy,
            holding_period_filter=req.holding_period,
            regime_filter=req.regime,
            min_expected_return=req.min_expected_return,
            min_rr=req.min_rr,
            min_reliability=req.min_reliability,
            min_rel_volume=req.min_rel_volume,
            preset=req.preset,
            limit=req.limit,
        )
