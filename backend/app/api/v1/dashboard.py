"""Main Quantitative Terminal Dashboard Summary Endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.concurrency import heavy_job_slot
from app.core.security import require_auth
from app.db.session import get_db
from app.schemas.market_data import ProviderCapabilityOut
from app.schemas.signal import HorizonType, SignalAction
from app.schemas.terminal import DashboardSummaryResponse
from app.services.market_service import get_shared_market_service
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/dashboard", tags=["Terminal Dashboard"])
_market_service = get_shared_market_service()
_signal_service = get_shared_signal_service()


@router.get("/summary", response_model=DashboardSummaryResponse)
async def get_dashboard_summary(
    universe: str = Query("NIFTY50"),
    include_multi_horizon: bool = Query(
        True,
        description=(
            "When false, run only the short-term scan and return empty intraday and swing lists. "
            "The client uses this to paint the dashboard first and load the slower horizons after."
        ),
    ),
    db: AsyncSession = Depends(get_db),
    principal: str = Depends(require_auth),
) -> DashboardSummaryResponse:
    """Aggregate real market overview, multi-horizon opportunities, volume leaders & AI alerts."""
    overview = await _market_service.get_market_overview(db=db)
    caps = _market_service.data_engine.list_provider_capabilities()
    providers = [ProviderCapabilityOut(**c) for c in caps]

    async with heavy_job_slot(principal, "dashboard_summary"):
        short_scan = await _signal_service.run_screener(
            horizon=HorizonType.SHORT_TERM, universe=universe, limit=6
        )
        intraday_items = []
        swing_items = []
        if include_multi_horizon:
            intraday_scan = await _signal_service.run_screener(
                horizon=HorizonType.INTRADAY, universe=universe, limit=4
            )
            swing_scan = await _signal_service.run_screener(
                horizon=HorizonType.SWING, universe=universe, limit=4
            )
            intraday_items = intraday_scan.items[:5]
            swing_items = swing_scan.items[:5]

    all_short = short_scan.items
    top_bullish = [
        item for item in all_short if item.action == SignalAction.BUY
    ][:5]
    top_bearish = [
        item for item in all_short if item.action == SignalAction.SELL
    ][:5]
    unusual_volume = sorted(
        [item for item in all_short if item.relative_volume >= 1.25],
        key=lambda x: x.relative_volume,
        reverse=True,
    )[:5]

    tracked = _signal_service.duplicate_controller.list_tracked()
    recent_alerts = [
        {
            "signal_id": t.signal_id,
            "symbol": t.symbol,
            "exchange": t.exchange,
            "direction": t.direction,
            "horizon": t.horizon,
            "strategy_name": t.strategy_name,
            "status": t.status,
            "entry_price": t.entry_price,
            "stop_loss": t.stop_loss,
            "last_updated": t.last_updated.isoformat(),
        }
        for t in tracked[:10]
    ]

    return DashboardSummaryResponse(
        overview=overview,
        providers=providers,
        top_bullish=top_bullish,
        top_bearish=top_bearish,
        short_term_signals=all_short[:6],
        intraday_opportunities=intraday_items,
        swing_opportunities=swing_items,
        unusual_volume_stocks=unusual_volume,
        recent_alerts=recent_alerts,
        generated_at_iso=datetime.now(timezone.utc).isoformat(),
    )
