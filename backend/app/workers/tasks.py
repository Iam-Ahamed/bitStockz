"""Celery background tasks respecting NSE calendar, sessions & controlled MLOps."""

import asyncio
from typing import List, Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import AsyncSessionLocal
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.schemas.signal import HorizonType
from app.services.mlops_service import get_shared_mlops_service
from app.services.refresh_service import IncrementalRefreshService
from app.services.signal_service import get_shared_signal_service
from app.workers.celery_app import celery_app

logger = get_logger(__name__)


@celery_app.task(name="app.workers.tasks.scheduled_incremental_refresh")
def scheduled_incremental_refresh(timeframes: Optional[List[str]] = None) -> dict:
    """Incrementally ingest missing bars, resample higher TFs, invalidate cache & refresh signals."""
    tfs = timeframes or ["1d"]
    intraday_tfs = [t for t in tfs if t in ("1m", "3m", "5m", "15m", "30m", "1h")]
    if intraday_tfs and not NSETradingCalendar.is_intraday_scan_allowed():
        return {"skipped": True, "reason": f"Market session closed ({NSETradingCalendar.get_session_status()})"}

    async def _run() -> dict:
        svc = IncrementalRefreshService()
        async with AsyncSessionLocal() as db:
            resp = await svc.refresh_incremental(db=db, timeframes=tfs)
            return resp.model_dump(mode="json")

    result = asyncio.run(_run())
    logger.info(
        "scheduled_incremental_refresh_completed",
        data_source=result.get("data_source"),
        freshness=result.get("freshness_status"),
        signals=result.get("signals_recalculated"),
    )
    return result


@celery_app.task(name="app.workers.tasks.scheduled_interval_scan")
def scheduled_interval_scan(interval: str = "15m", horizon: str = "short_term") -> dict:
    """Calendar-aware scheduled market scan for 1m/3m/5m/15m/30m/1d/1wk intervals."""
    if interval in ("1m", "3m", "5m", "15m", "30m", "1h") and not NSETradingCalendar.is_intraday_scan_allowed():
        return {
            "skipped": True,
            "interval": interval,
            "reason": f"Outside live market hours ({NSETradingCalendar.get_session_status()})",
        }
    service = get_shared_signal_service()
    settings = get_settings()
    if interval in ("1m", "3m"):
        caps = service.data_engine.list_provider_capabilities()
        has_live_broker = any(c.get("configured") and c.get("provider_name") != "yfinance_delayed" for c in caps)
        if not has_live_broker:
            return {
                "skipped": True,
                "interval": interval,
                "reason": "1m/3m scheduled scan skipped without licensed real-time broker feed.",
            }
    is_intraday = interval in ("1m", "3m", "5m", "15m", "30m", "1h")
    scan_universe = settings.CELERY_INTRADAY_SCAN_UNIVERSE if is_intraday else settings.CELERY_EOD_SCAN_UNIVERSE
    h = HorizonType(horizon)
    res = asyncio.run(service.run_screener(horizon=h, universe=scan_universe, limit=12))
    logger.info(
        "scheduled_interval_scan_completed",
        interval=interval,
        horizon=horizon,
        universe=scan_universe,
        scanned=res.scanned_count,
    )
    return {"interval": interval, "horizon": horizon, "universe": scan_universe, "scanned_count": res.scanned_count, "eligible_count": res.eligible_count}


@celery_app.task(name="app.workers.tasks.scheduled_market_scan")
def scheduled_market_scan(horizon: str = "short_term") -> dict:
    """Backward-compatible wrapper for scheduled universe scan."""
    return scheduled_interval_scan(interval="1d", horizon=horizon)


@celery_app.task(name="app.workers.tasks.scheduled_model_evaluation")
def scheduled_model_evaluation() -> dict:
    """Run 10-step controlled continuous learning pipeline (never retrains blindly without drift/checks)."""
    mlops = get_shared_mlops_service()
    results = []
    for sym in ("RELIANCE", "TCS", "HDFCBANK", "ICICIBANK"):
        results.append(mlops.run_controlled_learning_cycle(symbol=sym, horizon=HorizonType.SHORT_TERM, force_retrain=False))
    logger.info("scheduled_model_evaluation_completed", count=len(results))
    return {"evaluated": results}


@celery_app.task(name="app.workers.tasks.scheduled_research_cycle")
def scheduled_research_cycle() -> dict:
    """Bounded autonomous research cycle: collect data, run experiments, update reports.

    Research never mutates live trading config and never promotes a champion.  Eligible
    challengers are surfaced for explicit human approval via the API.  A single
    hypothesis failure is recovered per-experiment inside ``run_cycle`` so the cycle
    still completes and reports honestly.
    """
    settings = get_settings()
    if not (settings.RESEARCH_ENABLED and settings.RESEARCH_CYCLE_ENABLED):
        return {"skipped": True, "reason": "research cycle disabled"}
    from app.services.research_service import get_shared_research_service

    try:
        service = get_shared_research_service()
        report = service.run_cycle()
        logger.info(
            "scheduled_research_cycle_completed",
            experiments=len(report.get("results", [])),
            errors=len(report.get("errors", [])),
            approval_required=report.get("approval_required"),
        )
        return report
    except Exception as exc:  # never crash the beat worker
        logger.error("scheduled_research_cycle_failed", error=str(exc))
        return {"status": "FAILED", "error": str(exc)}
