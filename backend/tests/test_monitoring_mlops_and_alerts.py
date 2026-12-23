"""Tests for Market Calendar Halts/Special Sessions, 12-Step Refresh, Signal Monitoring, Alerts & Controlled MLOps."""

from datetime import date, datetime, time, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from app.engines.alerts.monitoring_engine import MonitoringEventType, SignalMonitoringEngine
from app.engines.alerts.notifier import AlertNotificationEngine
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.engines.data_ingestion.providers.base import FreshnessStatus
from app.engines.data_ingestion.validator import ValidationReport
from app.schemas.screener import ScreenerItem
from app.schemas.signal import HorizonType, SignalAction
from app.schemas.terminal import PaperTradeOut
from app.services.automation_service import AutomationOrchestratorService
from app.services.mlops_service import ContinuousLearningService
from app.services.refresh_service import IncrementalRefreshService

IST = ZoneInfo("Asia/Kolkata")


def test_calendar_special_session_halts_and_intraday_gating() -> None:
    try:
        # Saturday special session allowed during registered window, blocked outside
        special_dt = datetime(2026, 2, 1, 11, 0, tzinfo=IST)
        assert NSETradingCalendar.get_session_status(special_dt) == "SPECIAL_SESSION"
        assert NSETradingCalendar.is_intraday_scan_allowed(special_dt) is True

        # Regular after-hours evening blocks intraday scanning
        evening = datetime(2026, 12, 4, 20, 0, tzinfo=IST)
        assert NSETradingCalendar.get_session_status(evening) == "AFTER_HOURS"
        assert NSETradingCalendar.is_intraday_scan_allowed(evening) is False

        # Exchange-wide halt blocks scanning even during market hours
        NSETradingCalendar.set_trading_halt(True, "Index 10% Circuit Freeze")
        midday = datetime(2026, 12, 4, 11, 0, tzinfo=IST)
        assert NSETradingCalendar.get_session_status(midday) == "TRADING_HALT"
        assert NSETradingCalendar.is_intraday_scan_allowed(midday) is False
    finally:
        NSETradingCalendar.set_trading_halt(False)


@pytest.mark.asyncio
async def test_monitoring_12_events_and_alert_preferences(tmp_path: Path) -> None:
    mon = SignalMonitoringEngine()
    now_iso = datetime.now(timezone.utc).isoformat()
    item = ScreenerItem(
        signal_id="SIG-RELIANCE-1",
        symbol="RELIANCE",
        name="Reliance",
        exchange="NSE",
        sector="Oil & Gas",
        market_cap_tier="LARGE_CAP",
        last_price=2550.0,
        change_pct=1.8,
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        strategy_name="ST_20D_BREAKOUT_VWAP_OB",
        quality_level="High-quality setup",
        ranking_score=84.0,
        confidence_score=76.0,
        composite_score=80.0,
        entry_price=2550.0,
        entry_zone=[2540.0, 2555.0],
        stop_loss=2500.0,
        target_1=2625.0,
        target_2=2680.0,
        target_3=2740.0,
        expected_return_pct=2.94,
        risk_reward_ratio=1.8,
        expected_holding_period="2-7 trading days",
        calibrated_ml_probability=0.66,
        prob_target1_before_sl=0.64,
        prediction_uncertainty=0.15,
        model_agreement=0.88,
        prediction_reliability=0.81,
        regime="STRONG_BULLISH_TREND",
        mtf_alignment_summary="STRONG_CONFLUENCE (+62)",
        sector_strength_pct=1.4,
        relative_strength_pct=2.1,
        relative_volume=2.0,
        rsi_14=61.0,
        avg_daily_turnover_cr=800.0,
        categories=["TWENTY_DAY_BREAKOUT", "LIQUIDITY_SWEEP_WATCH", "SMC_BULLISH", "FVG_RETEST_WATCH", "HIGH_VOLATILITY_WARNING"],
        why_selected=["Breakout confirmed"],
        primary_driver="VWAP reclaim",
        created_at=now_iso,
        last_data_update=now_iso,
        expires_at=now_iso,
        invalidation_condition="Close < 2500",
        signal_status="ACTIVE",
        is_duplicate=False,
    )
    closed_pt = PaperTradeOut(
        trade_id="PT-123",
        symbol="TCS",
        exchange="NSE",
        side="BUY",
        horizon="short_term",
        strategy_name="EMA20",
        regime_at_entry="BULL",
        entry_price=4000.0,
        exit_price=4100.0,
        quantity=5,
        allocated_capital_inr=20000.0,
        risk_to_stop_inr=400.0,
        status="CLOSED",
        exit_reason="TARGET_HIT",
        opened_at=now_iso,
        closed_at=now_iso,
    )

    events = mon.evaluate_cycle(
        screener_items=[item],
        current_regime="STRONG_BULLISH_TREND",
        closed_paper_trades=[closed_pt],
        tracked_invalidations=[{"signal_id": "SIG-OLD", "symbol": "INFY", "invalidation_condition": "SL breach"}],
    )
    ev_types = {e["event_type"] for e in events}
    for expected in (
        MonitoringEventType.NEW_BULLISH_SETUP.value,
        MonitoringEventType.BREAKOUT.value,
        MonitoringEventType.LIQUIDITY_SWEEP.value,
        MonitoringEventType.ORDER_BLOCK_RETEST.value,
        MonitoringEventType.FVG_RETEST.value,
        MonitoringEventType.VWAP_RECLAIM.value,
        MonitoringEventType.TARGET_ACHIEVED.value,
        MonitoringEventType.SIGNAL_INVALIDATION.value,
    ):
        assert expected in ev_types

    # Multi-channel preferences & honest UNCONFIGURED reporting when Telegram/SMTP missing
    notifier = AlertNotificationEngine(state_path=tmp_path / "alerts_state.json")
    notifier.update_preferences({"telegram_enabled": True, "email_enabled": True, "in_app_enabled": True})
    delivery = await notifier.dispatch_event(events[0])
    assert delivery["in_app"] == "RECORDED"
    assert delivery["telegram"] == "UNCONFIGURED"
    assert delivery["email"] == "UNCONFIGURED"
    assert len(notifier.list_alerts()) == 1
    assert notifier.acknowledge_alert(events[0]["alert_id"]) is True


def test_continuous_learning_outcome_maturity_gate(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    mock_store = MagicMock()
    mock_store.get_coverage_and_breakdowns.return_value = {"available": False}
    mock_store.get_errors.return_value = []
    mlops = ContinuousLearningService(
        state_path=tmp_path / "mlops_state.json",
        artifacts_root=tmp_path / "artifacts",
        prediction_store=mock_store,
    )
    dates = pd.date_range("2026-01-01", periods=15, freq="B", tz="UTC")
    df = pd.DataFrame(
        {
            "open": np.linspace(100.0, 120.0, 15),
            "high": np.linspace(101.0, 121.0, 15),
            "low": np.linspace(99.0, 119.0, 15),
            "close": np.linspace(100.5, 120.5, 15),
            "volume": [1_000_000] * 15,
        },
        index=dates,
    )

    # Prediction at bar 0 (15 bars ago -> >= 5 horizon lag -> mature & verifiable)
    mlops.record_prediction("RELIANCE", "short_term", 0.68, 0.85, "BULL", 100.5, str(dates[0]))
    # Prediction at bar 12 (only 2 bars after -> immature -> MUST NOT verify or leak!)
    mlops.record_prediction("RELIANCE", "short_term", 0.62, 0.80, "BULL", 117.0, str(dates[12]))

    res = mlops.verify_mature_outcomes({"RELIANCE": df})
    assert res["newly_verified"] == 1
    assert res["pending_incomplete_horizon"] == 1
    assert res["total_verified"] == 1

    summ = mlops.get_monitoring_summary("RELIANCE", "short_term")
    assert summ["verified_outcomes_count"] == 1
    assert summ["pending_outcomes_count"] == 1
    assert summ["performance_metrics"]["prediction_accuracy"] == 1.0
    assert summ["performance_metrics"]["brier_score"] is not None


@pytest.mark.asyncio
async def test_automation_safety_lock_and_manual_refresh_orchestration(tmp_path: Path) -> None:
    auto = AutomationOrchestratorService(state_path=tmp_path / "automation_state.json")
    st = auto.get_full_status()
    assert st["auto_trading_enabled"] is False
    assert all(iv in st["scan_intervals"] for iv in ("1m", "3m", "5m", "15m", "30m", "1d", "1wk"))

    # Intraday scan skipped outside live market hours unless bypassed
    with patch.object(NSETradingCalendar, "is_intraday_scan_allowed", return_value=False):
        skip_res = await auto.execute_scan_and_monitor(interval="5m", bypass_market_hours=False)
        assert skip_res["status"] == "SKIPPED"

    # 12-step manual refresh orchestration test with mocked market data
    ref_svc = IncrementalRefreshService()
    idx = pd.date_range("2026-10-01", periods=45, freq="B", tz=IST)
    df = pd.DataFrame(
        {
            "open": np.linspace(1000.0, 1050.0, 45),
            "high": np.linspace(1010.0, 1060.0, 45),
            "low": np.linspace(995.0, 1045.0, 45),
            "close": np.linspace(1005.0, 1055.0, 45),
            "volume": [2_000_000] * 45,
        },
        index=idx,
    )
    fake_rep = ValidationReport(passed=True, cleaned_df=df, data_age_seconds=5.0)
    with (
        patch.object(ref_svc.data_engine, "fetch_ohlcv", return_value=fake_rep),
        patch.object(ref_svc, "_invalidate_symbol_caches", new=AsyncMock(return_value=2)),
    ):
        ref_svc.data_engine.last_fetch_meta = {
            "provider_name": "kite_connect",
            "freshness_status": FreshnessStatus.LIVE.value,
        }
        job = await ref_svc.orchestrate_refresh(db=None, symbols=["RELIANCE"], timeframes=["1d"])

    assert job["progress_pct"] == 100
    assert job["status"] in ("COMPLETED", "COMPLETED_WITH_WARNINGS")
    assert len(job["steps_completed"]) >= 4
    assert job["exact_update_timestamp"] is not None
