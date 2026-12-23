"""Main Quantitative Terminal Dashboard Summary Endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import require_auth
from app.db.session import get_db
from app.schemas.market_data import ProviderCapabilityOut
from app.schemas.terminal import (
    DashboardHorizonsResponse,
    DashboardSignalsResponse,
    DashboardSummaryResponse,
)
from app.services.market_service import get_shared_market_service
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/dashboard", tags=["Terminal Dashboard"])
_market_service = get_shared_market_service()
_signal_service = get_shared_signal_service()


def _redact_non_ready_dashboard_items(items: list) -> list:
    """Hide stored ML probabilities unless the item's model is recorded as production-ready."""
    mm = _signal_service.ml_engine.model_manager
    out = []
    for item in items or []:
        ver = getattr(item, "model_version", None)
        scope = getattr(item, "model_scope", None)
        sym = getattr(item, "symbol", "")
        hor = getattr(getattr(item, "horizon", None), "value", getattr(item, "horizon", "short_term"))
        ready = bool(getattr(item, "ml_production_ready", False)) and mm.is_version_production_ready(
            sym, str(hor), ver, scope
        )
        if not ready and any(
            getattr(item, f, None) is not None
            for f in (
                "calibrated_ml_probability",
                "prob_target1_before_sl",
                "prediction_uncertainty",
                "model_agreement",
                "prediction_reliability",
            )
        ):
            item = item.model_copy(
                update={
                    "calibrated_ml_probability": None,
                    "prob_target1_before_sl": None,
                    "prediction_uncertainty": None,
                    "model_agreement": None,
                    "prediction_reliability": None,
                    "ml_production_ready": False,
                }
            )
        out.append(item)
    return out


def _read_or_start_horizon_panel(universe: str):
    """Return (intraday, swing, pending) from cache, or start the background job."""
    panel = _signal_service.get_cached_horizon_panel(universe)
    if panel is not None:
        return panel["intraday"], panel["swing"], False
    _signal_service.start_horizon_panel_scan(
        universe,
        limit=4,
        max_deep_candidates=int(get_settings().DASHBOARD_PREVIEW_MAX_DEEP_CANDIDATES),
    )
    return [], [], True


async def _read_or_start_short_panel(universe: str):
    """Return (panel, pending) from cache, or start the lightweight background preview."""
    preview_cap = int(get_settings().DASHBOARD_PREVIEW_MAX_DEEP_CANDIDATES)
    panel = await _signal_service.get_cached_short_panel(universe, preview_cap)
    if panel is not None:
        return panel, False
    _signal_service.start_short_panel_scan(universe, preview_cap, limit=6)
    return {
        "top_bullish": [],
        "top_bearish": [],
        "short_term_signals": [],
        "unusual_volume_stocks": [],
    }, True


@router.get("/horizons", response_model=DashboardHorizonsResponse)
async def get_dashboard_horizons(universe: str = Query("NIFTY50")) -> DashboardHorizonsResponse:
    """Read the cached intraday/swing panel or start its background job.

    This endpoint never waits on a scan.
    """
    intraday_items, swing_items, pending = _read_or_start_horizon_panel(universe)
    return DashboardHorizonsResponse(
        universe=universe,
        intraday_opportunities=_redact_non_ready_dashboard_items(intraday_items),
        swing_opportunities=_redact_non_ready_dashboard_items(swing_items),
        horizons_pending=pending,
        generated_at_iso=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/signals", response_model=DashboardSignalsResponse)
async def get_dashboard_signals(universe: str = Query("NIFTY50")) -> DashboardSignalsResponse:
    """Read the cached short-term preview or start its background job.

    This endpoint never waits on a scan.
    """
    panel, pending = await _read_or_start_short_panel(universe)
    return DashboardSignalsResponse(
        universe=universe,
        top_bullish=_redact_non_ready_dashboard_items(panel["top_bullish"]),
        top_bearish=_redact_non_ready_dashboard_items(panel["top_bearish"]),
        short_term_signals=_redact_non_ready_dashboard_items(panel["short_term_signals"]),
        unusual_volume_stocks=_redact_non_ready_dashboard_items(panel["unusual_volume_stocks"]),
        signals_pending=pending,
        generated_at_iso=datetime.now(timezone.utc).isoformat(),
    )


@router.get("/summary", response_model=DashboardSummaryResponse)
async def get_dashboard_summary(
    universe: str = Query("NIFTY50"),
    include_multi_horizon: bool = Query(
        True,
        description=(
            "When false, only serve the cached short-term preview and pending flag without "
            "starting the intraday/swing panel. When true, also return the cached intraday "
            "and swing lists, or start that background scan and set horizons_pending=true. "
            "This request never waits for any scan."
        ),
    ),
    db: AsyncSession = Depends(get_db),
    principal: str = Depends(require_auth),
) -> DashboardSummaryResponse:
    """Aggregate real market overview, multi-horizon opportunities, volume leaders & AI alerts."""
    overview = await _market_service.get_market_overview(db=db)
    caps = _market_service.data_engine.list_provider_capabilities()
    providers = [ProviderCapabilityOut(**c) for c in caps]

    short_panel, signals_pending = await _read_or_start_short_panel(universe)
    intraday_items = []
    swing_items = []
    horizons_pending = False
    if include_multi_horizon:
        # The slow intraday and swing scans run as a background job, not inside this request.
        # Serve the cached panel when ready; otherwise start the job and report it as pending.
        intraday_items, swing_items, horizons_pending = _read_or_start_horizon_panel(universe)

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
        top_bullish=_redact_non_ready_dashboard_items(short_panel["top_bullish"]),
        top_bearish=_redact_non_ready_dashboard_items(short_panel["top_bearish"]),
        short_term_signals=_redact_non_ready_dashboard_items(short_panel["short_term_signals"]),
        intraday_opportunities=_redact_non_ready_dashboard_items(intraday_items),
        swing_opportunities=_redact_non_ready_dashboard_items(swing_items),
        unusual_volume_stocks=_redact_non_ready_dashboard_items(short_panel["unusual_volume_stocks"]),
        recent_alerts=recent_alerts,
        horizons_pending=horizons_pending,
        signals_pending=signals_pending,
        generated_at_iso=datetime.now(timezone.utc).isoformat(),
    )
