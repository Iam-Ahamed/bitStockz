"""Continuous Market Monitoring, Configurable Interval Scanner & Automation Safety Service."""

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from app.api.ws import broadcast_ws_event
from app.core.logging import get_logger
from app.core.security import atomic_write_json, locked_read_json, sanitize_external_error
from app.engines.alerts.monitoring_engine import SignalMonitoringEngine
from app.engines.alerts.notifier import get_shared_alert_engine
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.schemas.signal import HorizonType
from app.services.mlops_service import get_shared_mlops_service
from app.services.portfolio_service import get_shared_portfolio_service
from app.services.refresh_service import get_shared_refresh_service
from app.services.signal_service import get_shared_signal_service

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_AUTOMATION_PATH = Path(__file__).resolve().parents[2] / "data" / "automation_state.json"

INTERVAL_SECONDS: Dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1d": 86400,
    "1wk": 604800,
}

INTERVAL_HORIZON: Dict[str, HorizonType] = {
    "1m": HorizonType.SCALPING,
    "3m": HorizonType.SCALPING,
    "5m": HorizonType.SCALPING,
    "15m": HorizonType.INTRADAY,
    "30m": HorizonType.INTRADAY,
    "1d": HorizonType.SHORT_TERM,
    "1wk": HorizonType.SWING,
}


class AutomationOrchestratorService:
    """Runs calendar-aware interval scanning, signal monitoring, logs & safety enforcement."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = state_path or DEFAULT_AUTOMATION_PATH
        self.monitor_engine = SignalMonitoringEngine()
        self._bg_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    @staticmethod
    def _default_intervals() -> Dict[str, Dict[str, Any]]:
        return {
            "1m": {"enabled": False, "intraday": True, "horizon": "scalping", "last_run_at": None, "last_status": "IDLE"},
            "3m": {"enabled": False, "intraday": True, "horizon": "scalping", "last_run_at": None, "last_status": "IDLE"},
            "5m": {"enabled": True, "intraday": True, "horizon": "scalping", "last_run_at": None, "last_status": "IDLE"},
            "15m": {"enabled": True, "intraday": True, "horizon": "intraday", "last_run_at": None, "last_status": "IDLE"},
            "30m": {"enabled": False, "intraday": True, "horizon": "intraday", "last_run_at": None, "last_status": "IDLE"},
            "1d": {"enabled": True, "intraday": False, "horizon": "short_term", "last_run_at": None, "last_status": "IDLE"},
            "1wk": {"enabled": True, "intraday": False, "horizon": "swing", "last_run_at": None, "last_status": "IDLE"},
        }

    def _default_state(self) -> Dict[str, Any]:
        return {
            "automation_enabled": True,
            "auto_trading_enabled": False,  # Strictly locked disabled by default for safety
            "intervals": self._default_intervals(),
            "last_successful_scan_at": None,
            "failed_jobs_count": 0,
            "logs": [],
        }

    def _load(self) -> Dict[str, Any]:
        data = locked_read_json(self.state_path)
        if not isinstance(data, dict):
            return self._default_state()
        base = self._default_state()
        merged_intervals = base["intervals"]
        for k, v in data.get("intervals", {}).items():
            if k in merged_intervals:
                merged_intervals[k] = {**merged_intervals[k], **v}
        return {
            "automation_enabled": bool(data.get("automation_enabled", True)),
            "auto_trading_enabled": False,  # Always enforce safety default
            "intervals": merged_intervals,
            "last_successful_scan_at": data.get("last_successful_scan_at"),
            "failed_jobs_count": int(data.get("failed_jobs_count", 0)),
            "logs": list(data.get("logs", [])),
        }

    def _save(self, state: Dict[str, Any]) -> None:
        state["logs"] = state.get("logs", [])[:120]
        state["auto_trading_enabled"] = False
        atomic_write_json(self.state_path, state)

    def append_log(self, level: str, job: str, message: str) -> None:
        state = self._load()
        state["logs"].insert(
            0,
            {
                "log_id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
                "timestamp": datetime.now(tz=IST).isoformat(),
                "level": level,
                "job": job,
                "message": message,
            },
        )
        if level == "ERROR":
            state["failed_jobs_count"] = int(state.get("failed_jobs_count", 0)) + 1
        self._save(state)

    def update_config(
        self,
        automation_enabled: Optional[bool] = None,
        intervals: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Any]:
        state = self._load()
        if automation_enabled is not None:
            state["automation_enabled"] = automation_enabled
        if intervals:
            for tf, en in intervals.items():
                if tf in state["intervals"]:
                    state["intervals"][tf]["enabled"] = bool(en)
        self._save(state)
        self.append_log("INFO", "CONFIG", f"Updated scanning config (automation={state['automation_enabled']})")
        return state

    async def execute_scan_and_monitor(
        self,
        interval: str = "1d",
        universe: str = "NIFTY50",
        bypass_market_hours: bool = False,
    ) -> Dict[str, Any]:
        """Run calendar-gated market scan, open paper-trade checks & 12-event monitoring."""
        state = self._load()
        now_ist = datetime.now(tz=IST)
        is_intraday = interval in ("1m", "3m", "5m", "15m", "30m", "1h")

        if is_intraday and not bypass_market_hours and not NSETradingCalendar.is_intraday_scan_allowed(now_ist):
            reason = f"Skipped {interval} intraday scan outside market hours ({NSETradingCalendar.get_session_status(now_ist)})."
            if interval in state["intervals"]:
                state["intervals"][interval]["last_status"] = "SKIPPED_MARKET_CLOSED"
            self._save(state)
            self.append_log("INFO", f"SCAN_{interval}", reason)
            return {"status": "SKIPPED", "interval": interval, "reason": reason}

        sig_svc = get_shared_signal_service()
        port_svc = get_shared_portfolio_service()
        alert_eng = get_shared_alert_engine()
        horizon = INTERVAL_HORIZON.get(interval, HorizonType.SHORT_TERM)

        try:
            scr = await sig_svc.run_screener(horizon=horizon, universe=universe, limit=12)
            closed_pts = await asyncio.to_thread(port_svc.evaluate_open_trades_against_market)
            regime = scr.items[0].regime if scr.items else "SIDEWAYS_MARKET"
            tracked_inv = [
                {
                    "signal_id": t.signal_id,
                    "symbol": t.symbol,
                    "invalidation_condition": t.invalidation_condition,
                }
                for t in sig_svc.duplicate_controller.list_tracked()
                if t.status == "INVALIDATED"
            ]

            events = self.monitor_engine.evaluate_cycle(
                screener_items=scr.items,
                current_regime=regime,
                closed_paper_trades=closed_pts,
                tracked_invalidations=tracked_inv,
            )

            dispatched = []
            for ev in events:
                d_res = await alert_eng.dispatch_event(ev)
                dispatched.append({"alert": ev, "delivery": d_res})
                try:
                    await broadcast_ws_event({"event": "MONITORING_ALERT", "alert": ev})
                except Exception:
                    pass

            ts_iso = datetime.now(tz=IST).isoformat()
            state = self._load()
            state["last_successful_scan_at"] = ts_iso
            if interval in state["intervals"]:
                state["intervals"][interval]["last_run_at"] = ts_iso
                state["intervals"][interval]["last_status"] = f"OK ({len(scr.items)} items, {len(events)} alerts)"
            self._save(state)

            msg = f"Completed {interval} scan ({scr.eligible_count} eligible, {len(events)} monitoring events)"
            self.append_log("INFO", f"SCAN_{interval}", msg)
            try:
                await broadcast_ws_event(
                    {
                        "event": "SCAN_COMPLETED",
                        "interval": interval,
                        "eligible_count": scr.eligible_count,
                        "alerts_triggered": len(events),
                        "timestamp_utc": ts_iso,
                    }
                )
            except Exception:
                pass
            return {
                "status": "COMPLETED",
                "interval": interval,
                "horizon": horizon.value,
                "eligible_count": scr.eligible_count,
                "alerts_triggered": len(events),
                "paper_trades_closed": len(closed_pts),
                "timestamp": ts_iso,
            }
        except Exception as exc:
            safe_err = sanitize_external_error(exc)
            self.append_log("ERROR", f"SCAN_{interval}", f"Scan failed: {safe_err}")
            return {"status": "FAILED", "interval": interval, "error": safe_err}

    async def _scheduler_loop(self) -> None:
        logger.info("continuous_monitoring_loop_started")
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=35.0)
        except asyncio.TimeoutError:
            pass
        while not self._stop_event.is_set():
            try:
                state = self._load()
                if state.get("automation_enabled"):
                    now = datetime.now(tz=IST)
                    for iv, cfg in state.get("intervals", {}).items():
                        if not cfg.get("enabled"):
                            continue
                        if cfg.get("intraday") and not NSETradingCalendar.is_intraday_scan_allowed(now):
                            continue
                        last_str = cfg.get("last_run_at")
                        due = False
                        if not last_str:
                            due = True
                        else:
                            try:
                                last_dt = datetime.fromisoformat(last_str)
                                due = (now - last_dt).total_seconds() >= INTERVAL_SECONDS.get(iv, 900)
                            except Exception:
                                due = True
                        if due:
                            # Heavy fetch/ML work inside run_screener is offloaded to worker threads,
                            # keeping execute_scan_and_monitor on the main event loop for WS broadcasts.
                            await self.execute_scan_and_monitor(interval=iv, universe="NIFTY50")
            except Exception as exc:
                logger.warning("scheduler_tick_error", error=str(exc))

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=20.0)
            except asyncio.TimeoutError:
                pass

    def start_background_loop(self) -> None:
        if self._bg_task is None or self._bg_task.done():
            self._stop_event.clear()
            self._bg_task = asyncio.create_task(self._scheduler_loop())

    async def stop_background_loop(self) -> None:
        self._stop_event.set()
        if self._bg_task is not None:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except Exception:
                pass
            self._bg_task = None

    def get_full_status(self) -> Dict[str, Any]:
        state = self._load()
        cal = NSETradingCalendar.get_calendar_state()
        ref_svc = get_shared_refresh_service()
        sig_svc = get_shared_signal_service()
        mlops = get_shared_mlops_service()
        alert_eng = get_shared_alert_engine()

        caps = ref_svc.data_engine.list_provider_capabilities()
        configured_provs = [c["display_name"] for c in caps if c.get("configured")]
        freshness = ref_svc.data_engine.last_fetch_meta.get("freshness_status", "DELAYED")
        source = ref_svc.data_engine.last_fetch_meta.get("provider_name", "yfinance_delayed")

        ml_sum = mlops._load()
        active_sigs = [t for t in sig_svc.duplicate_controller.list_tracked() if t.status == "ACTIVE"]
        unack_alerts = alert_eng.list_alerts(limit=100, unacknowledged_only=True)

        return {
            "calendar": cal,
            "automation_enabled": state["automation_enabled"],
            "auto_trading_enabled": False,
            "safety_policy": "Automated real-money/broker execution is disabled by default; operating in analysis, alerting & paper-trading mode.",
            "last_data_refresh": ref_svc.last_successful_refresh_iso,
            "last_successful_scan": state.get("last_successful_scan_at"),
            "last_model_prediction": ml_sum.get("last_model_prediction_at"),
            "last_successful_training": ml_sum.get("last_successful_training_at"),
            "provider_connection_status": "CONFIGURED_LIVE" if configured_provs else "DELAYED_FALLBACK_ACTIVE",
            "active_providers": configured_provs or ["Yahoo Finance India Delayed"],
            "data_source": source,
            "data_delay_status": freshness,
            "active_signals_count": len(active_sigs),
            "unacknowledged_alerts_count": len(unack_alerts),
            "failed_jobs_count": state.get("failed_jobs_count", 0),
            "scan_intervals": state["intervals"],
            "recent_refresh_jobs": ref_svc.list_jobs(limit=8),
            "logs": state.get("logs", [])[:35],
        }


_SHARED_AUTOMATION_SERVICE: Optional[AutomationOrchestratorService] = None


def get_shared_automation_service() -> AutomationOrchestratorService:
    global _SHARED_AUTOMATION_SERVICE
    if _SHARED_AUTOMATION_SERVICE is None:
        _SHARED_AUTOMATION_SERVICE = AutomationOrchestratorService()
    return _SHARED_AUTOMATION_SERVICE
