"""Continuous Monitoring, Interval Configuration, Alerts, Compliance & Controlled MLOps Endpoints."""

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.api.ws import broadcast_ws_event
from app.core.security import require_auth, validate_symbol_input
from app.engines.alerts.notifier import get_shared_alert_engine
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.schemas.signal import HorizonType
from app.services.automation_service import get_shared_automation_service
from app.services.decision_ledger import get_shared_decision_ledger
from app.services.mlops_service import get_shared_mlops_service

router = APIRouter(prefix="/monitoring", tags=["Monitoring, Alerts & MLOps"])


class MonitoringConfigUpdate(BaseModel):
    automation_enabled: Optional[bool] = None
    intervals: Optional[Dict[str, bool]] = None
    trading_halt_active: Optional[bool] = None
    halt_reason: Optional[str] = Field(None, max_length=240)


class ScanNowRequest(BaseModel):
    interval: str = Field("1d", pattern="^(1m|3m|5m|15m|30m|1h|1d|1wk)$")
    universe: str = Field("NIFTY50", pattern="^(ALL|NIFTY50|NIFTY100|NIFTY200|NIFTY500|MIDCAP|SMALLCAP|BSE)$")
    bypass_market_hours: bool = False


class AlertPreferencesPatch(BaseModel):
    in_app_enabled: Optional[bool] = None
    telegram_enabled: Optional[bool] = None
    telegram_bot_token: Optional[str] = Field(None, max_length=256)
    telegram_chat_id: Optional[str] = Field(None, max_length=64)
    email_enabled: Optional[bool] = None
    email_to: Optional[str] = Field(None, max_length=256)
    smtp_host: Optional[str] = Field(None, max_length=128)
    smtp_port: Optional[int] = Field(None, ge=1, le=65535)
    smtp_user: Optional[str] = Field(None, max_length=128)
    smtp_password: Optional[str] = Field(None, max_length=256)
    web_push_enabled: Optional[bool] = None
    web_push_webhook_url: Optional[str] = Field(None, max_length=512)
    min_confidence: Optional[float] = Field(None, ge=0.0, le=100.0)
    enabled_event_types: Optional[List[str]] = Field(None, max_length=24)


class LearningCycleRequest(BaseModel):
    symbol: str = Field("RELIANCE", pattern=r"^[A-Za-z0-9._&-]{1,32}$")
    horizon: HorizonType = HorizonType.SHORT_TERM
    force_retrain: bool = False


@router.get("/status")
async def get_monitoring_status() -> Dict[str, Any]:
    """Return full live market status, calendar, last refresh/scan/prediction/training, providers & safety lock."""
    return await asyncio.to_thread(get_shared_automation_service().get_full_status)


@router.get("/compliance")
async def get_indian_regulatory_compliance() -> Dict[str, Any]:
    """Return Indian exchange licensing, broker API terms, and SEBI advisory/execution compliance posture."""
    return {
        "auto_trading_enabled": False,
        "advisory_status": "QUANTITATIVE_RESEARCH_AND_PAPER_TRADING_ONLY",
        "sebi_notice": (
            "bitStockz is an educational and quantitative research platform. Automated real-money order "
            "execution is disabled (auto_trading_enabled=False). Any live investment advisory or execution "
            "product in India requires applicable SEBI Research Analyst (RA) / Investment Adviser (IA) / Broker "
            "registration and exchange algo-approval compliance."
        ),
        "exchange_data_licensing": {
            "delayed_fallback": "Yahoo Finance (yfinance) feeds are delayed/EOD research fallbacks and never labeled LIVE.",
            "authorized_realtime_requirement": (
                "Real-time NSE/BSE Level-1/Level-2 distribution requires authorized exchange vendor agreements or "
                "individual per-user licensed broker API credentials (Kite Connect, Upstox v3, Angel SmartAPI, Dhan v2)."
            ),
            "unofficial_scraping_prohibited": True,
        },
        "broker_api_terms": {
            "per_user_oauth_isolation": "Broker access tokens must remain scoped per authorized user and never redistributed.",
            "no_execution_wiring": "Order-placement APIs are intentionally omitted until per-user broker OAuth & SEBI/exchange approvals are configured.",
        },
    }


@router.post("/config")
async def update_monitoring_config(req: MonitoringConfigUpdate, _: str = Depends(require_auth)) -> Dict[str, Any]:
    """Update configurable scan intervals (1m/3m/5m/15m/30m/1d/1wk), automation & halt flags."""
    if req.trading_halt_active is not None:
        NSETradingCalendar.set_trading_halt(req.trading_halt_active, req.halt_reason)
    auto = get_shared_automation_service()
    auto.update_config(automation_enabled=req.automation_enabled, intervals=req.intervals)
    return await asyncio.to_thread(auto.get_full_status)


@router.post("/scan-now")
async def trigger_monitoring_scan_now(req: ScanNowRequest, _: str = Depends(require_auth)) -> Dict[str, Any]:
    """Trigger immediate calendar-aware scan, paper-trade stop/target check & 12-event alerting."""
    return await get_shared_automation_service().execute_scan_and_monitor(
        interval=req.interval,
        universe=req.universe,
        bypass_market_hours=req.bypass_market_hours,
    )


@router.get("/alerts")
async def list_monitoring_alerts(
    limit: int = Query(50, ge=1, le=150),
    unacknowledged_only: bool = Query(False),
) -> List[Dict[str, Any]]:
    """Return in-app alert feed detected by SignalMonitoringEngine."""
    return get_shared_alert_engine().list_alerts(limit=limit, unacknowledged_only=unacknowledged_only)


@router.post("/alerts/{alert_id}/ack")
async def acknowledge_alert(alert_id: str, _: str = Depends(require_auth)) -> Dict[str, Any]:
    ok = get_shared_alert_engine().acknowledge_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {"acknowledged": True, "alert_id": alert_id}


@router.get("/alert-preferences")
async def get_alert_preferences(_: str = Depends(require_auth)) -> Dict[str, Any]:
    return get_shared_alert_engine().get_preferences(mask_secrets=True)


@router.put("/alert-preferences")
async def update_alert_preferences(
    patch: AlertPreferencesPatch, _: str = Depends(require_auth)
) -> Dict[str, Any]:
    clean = {k: v for k, v in patch.model_dump().items() if v is not None}
    try:
        return get_shared_alert_engine().update_preferences(clean)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/alerts/test")
async def send_test_alert(_: str = Depends(require_auth)) -> Dict[str, Any]:
    """Emit a test alert across enabled In-App, Telegram, Email & Web Push channels."""
    event = {
        "alert_id": f"TEST-{datetime.now(timezone.utc).strftime('%H%M%S')}",
        "event_type": "NEW_BULLISH_SETUP",
        "symbol": "RELIANCE",
        "title": "bitStockz Multi-Channel Alert Test",
        "message": "Verification alert confirming configured In-App, Telegram, Email & Web Push routing.",
        "severity": "INFO",
        "acknowledged": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metadata": {"test": True},
    }
    delivery = await get_shared_alert_engine().dispatch_event(event)
    await broadcast_ws_event({"event": "MONITORING_ALERT", "alert": event})
    return {"event": event, "delivery": delivery}


class RollbackModelRequest(BaseModel):
    symbol: str = "__POOLED__"
    horizon: HorizonType = HorizonType.SHORT_TERM
    target_version: Optional[str] = Field(default=None, pattern=r"^v\d+$")


@router.get("/mlops")
async def get_mlops_monitoring(
    symbol: str = Query("RELIANCE"),
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
) -> Dict[str, Any]:
    """Return live model accuracy, calibration ECE, Brier score, precision/recall, PSI drift, coverage & versions."""
    clean_sym = validate_symbol_input(symbol)
    return await asyncio.to_thread(
        get_shared_mlops_service().get_monitoring_summary, clean_sym, horizon.value
    )


@router.post("/mlops/run")
async def run_controlled_learning_cycle(
    req: LearningCycleRequest, _: str = Depends(require_auth)
) -> Dict[str, Any]:
    """Execute controlled 10-step learning pipeline off the event loop."""
    clean_sym = validate_symbol_input(req.symbol)
    return await asyncio.to_thread(
        get_shared_mlops_service().run_controlled_learning_cycle,
        clean_sym,
        req.horizon,
        req.force_retrain,
    )


@router.post("/mlops/label")
async def trigger_mature_labeling(_: str = Depends(require_auth)) -> Dict[str, Any]:
    """Run the mature cost-adjusted prediction labeling pipeline on demand."""
    return await asyncio.to_thread(get_shared_mlops_service().label_mature_predictions)


@router.post("/mlops/universe/run")
async def run_universe_learning_cycle(
    force_retrain: bool = Query(False),
    _: str = Depends(require_auth),
) -> Dict[str, Any]:
    """Run universe-wide mature labeling and pooled challenger evaluation off the scan path."""
    return await asyncio.to_thread(
        get_shared_mlops_service().run_universe_learning_cycle,
        None,
        None,
        force_retrain,
    )


@router.post("/mlops/rollback")
async def rollback_model_version(
    req: RollbackModelRequest, _: str = Depends(require_auth)
) -> Dict[str, Any]:
    """Roll back an active symbol or pooled horizon model to a prior known-good version."""
    mm = get_shared_mlops_service().model_manager
    sym = validate_symbol_input(req.symbol)
    try:
        if req.target_version:
            return await asyncio.to_thread(mm.rollback_to_version, sym, req.horizon.value, req.target_version)
        return await asyncio.to_thread(mm.rollback_to_previous, sym, req.horizon.value)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/logs")
async def get_automation_logs() -> List[Dict[str, Any]]:
    status = await asyncio.to_thread(get_shared_automation_service().get_full_status)
    return status["logs"]


@router.get("/strategy-health")
async def get_strategy_health_status() -> Dict[str, Any]:
    """Return rolling 30-trade strategy PF metrics and auto-disabled strategy status."""
    return await asyncio.to_thread(get_shared_decision_ledger().get_health_summary)


@router.post("/strategy-health/run")
async def trigger_daily_strategy_health_check(_: str = Depends(require_auth)) -> Dict[str, Any]:
    """Execute daily rolling 30-trade outcome verification & auto-disable job on demand."""
    return await get_shared_automation_service().run_daily_strategy_health_check()


@router.get("/forward-test")
async def get_forward_testing_dashboard() -> Dict[str, Any]:
    """Return Phase 5 3-month forward paper-testing dashboard metrics from isolated forward-test state."""
    from app.services.forward_test_service import get_shared_forward_test_service

    return await asyncio.to_thread(get_shared_forward_test_service().get_dashboard)


@router.post("/forward-test/run")
async def trigger_forward_test_step(
    run_date: Optional[str] = None,
    _: str = Depends(require_auth),
) -> Dict[str, Any]:
    """Execute one idempotent Phase 5 forward paper-test step (supports missed-run recovery by date)."""
    from datetime import date
    from app.services.forward_test_service import get_shared_forward_test_service

    parsed_dt = date.fromisoformat(run_date[:10]) if run_date else None
    return await asyncio.to_thread(get_shared_forward_test_service().run_daily_step, parsed_dt)
