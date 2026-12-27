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
        from app.db.session import create_worker_session_factory

        engine, session_factory = create_worker_session_factory()
        try:
            svc = IncrementalRefreshService()
            async with session_factory() as db:
                resp = await svc.refresh_incremental(db=db, timeframes=tfs)
                return resp.model_dump(mode="json")
        finally:
            await engine.dispose()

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
    """Run post-close universe-wide mature-label & pooled continuous-learning batch cycle.

    Replaces the legacy 4-symbol hard-coded loop. Training stays strictly off the
    interactive screener path and promotes challengers only when all predeclared gates pass.
    """
    mlops = get_shared_mlops_service()
    try:
        report = mlops.run_universe_learning_cycle(force_retrain=False)
        logger.info(
            "scheduled_model_evaluation_completed",
            universe=report.get("universe"),
            symbols_requested=report.get("symbols_requested"),
            horizons=report.get("horizons"),
            newly_labeled=(report.get("labeling") or {}).get("newly_labeled"),
            errors=len(report.get("errors", [])),
            status=report.get("status"),
        )
        return report
    except Exception as exc:
        logger.error("scheduled_model_evaluation_failed", error=str(exc))
        return {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}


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


@celery_app.task(name="app.workers.tasks.scheduled_bhavcopy_sync")
def scheduled_bhavcopy_sync(calendar_days: int = 7) -> dict:
    """Sync latest NSE UDiFF Bhavcopy + MTO delivery data after market close on NSE trading days."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.engines.data_ingestion.bhavcopy_sync import get_shared_bhavcopy_store
    from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
    from app.engines.market_intelligence.fii_dii_store import get_shared_fii_dii_store
    from app.engines.screener.eligibility import StockEligibilityFilter

    now_ist = datetime.now(tz=ZoneInfo("Asia/Kolkata"))
    if not NSETradingCalendar.is_trading_day(now_ist.date()):
        return {"skipped": True, "reason": f"Non-trading day ({now_ist.date().isoformat()})"}

    try:
        eng = get_shared_data_engine()
        selected = StockEligibilityFilter.select_universe(
            registry=eng.registry,
            universe_preset="NIFTY500",
        )
        allowed = {c.symbol.upper() for c in selected}
        summary = get_shared_bhavcopy_store().sync_recent_days(
            calendar_days=max(1, int(calendar_days)),
            max_workers=4,
            allowed_symbols=allowed,
        )
        summary["fii_dii_sync"] = get_shared_fii_dii_store().sync_latest()
        logger.info(
            "scheduled_bhavcopy_sync_completed",
            latest_trade_date=summary.get("latest_trade_date"),
            newly_synced_days=summary.get("newly_synced_days"),
            total_bars=summary.get("total_bars"),
        )
        return summary
    except Exception as exc:
        logger.error("scheduled_bhavcopy_sync_failed", error=str(exc))
        return {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}


@celery_app.task(name="app.workers.tasks.scheduled_pooled_model_training")
def scheduled_pooled_model_training(
    horizons: Optional[List[str]] = None,
    universe: str = "NIFTY500",
    calendar_days: int = 540,
) -> dict:
    """Train & evaluate pooled cross-sectional models for short_term & swing via PooledCrossSectionalTrainer."""
    from app.engines.ml.pooled_trainer import PooledCrossSectionalTrainer

    trainer = PooledCrossSectionalTrainer()
    out = {}
    for h in (horizons or ["short_term", "swing"]):
        try:
            out[h] = trainer.train_and_promote(
                horizon=h,
                universe=universe,
                calendar_days=int(calendar_days),
            )
        except Exception as exc:
            logger.error("scheduled_pooled_model_training_failed", horizon=h, error=str(exc))
            out[h] = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
    return out


@celery_app.task(name="app.workers.tasks.scheduled_outcome_evaluation")
def scheduled_outcome_evaluation() -> dict:
    """Resolve mature ledger signals against Bhavcopy EOD bars, compute rolling stats, and flag drift."""
    from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
    from app.services.decision_ledger import get_shared_decision_ledger

    try:
        ledger = get_shared_decision_ledger()
        data_engine = get_shared_data_engine()
        eval_res = ledger.evaluate_outcomes_against_market(data_engine=data_engine)
        disable_res = ledger.evaluate_rolling_auto_disable()
        analytics = ledger.compute_rolling_outcome_analytics(windows=(30, 60), persist=True)

        from app.engines.alerts.notifier import get_shared_alert_engine

        alert_engine = None
        try:
            alert_engine = get_shared_alert_engine()
        except Exception:
            logger.exception("scheduled_outcome_evaluation_alert_engine_init_failed")
            alert_engine = None

        degradation = ledger.check_degradation_and_alert(analytics=analytics, alert_engine=alert_engine)
        summary = {
            "evaluation": eval_res,
            "auto_disable": disable_res,
            "degradation": degradation,
            "total_resolved_30d": ((analytics.get("windows") or {}).get("30d") or {}).get("total_resolved", 0),
        }
        logger.info(
            "scheduled_outcome_evaluation_completed",
            newly_resolved=eval_res.get("newly_resolved"),
            retrain_recommended=degradation.get("retrain_recommended"),
        )
        return summary
    except Exception as exc:
        logger.error("scheduled_outcome_evaluation_failed", error=str(exc))
        return {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}


@celery_app.task(name="app.workers.tasks.scheduled_forward_test_daily")
def scheduled_forward_test_daily() -> dict:
    """Execute idempotent Phase 5 EOD forward paper-test step for frozen R_XSEC_RS_MONTHLY_V3."""
    from app.services.forward_test_service import get_shared_forward_test_service

    try:
        svc = get_shared_forward_test_service()
        meta_refresh = svc.refresh_daily_market_metadata()
        res = svc.run_daily_step()
        res["market_metadata_refresh"] = meta_refresh
        logger.info(
            "scheduled_forward_test_daily_completed",
            run_date=res.get("run_date"),
            status=res.get("status"),
            fills=res.get("fills_executed"),
            signals=res.get("signals_generated"),
        )
        return res
    except Exception as exc:
        logger.error("scheduled_forward_test_daily_failed", error=str(exc))
        return {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
