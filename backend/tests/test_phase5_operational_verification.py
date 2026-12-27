"""Phase 5 Operational Verification Tests: Scheduling, Drift, Idempotency, Next-Open Execution & Restart Persistence."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.services.forward_test_service import ForwardTestService
from app.workers.scan_schedule import build_beat_schedule

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parents[2]
REAL_FROZEN_CFG = ROOT_DIR / "docs" / "phase5_frozen_strategy_config.json"


def _make_bull_history(end_date: date, n_bars: int = 230, base: float = 100.0, drop_last_low: float | None = None, zero_vol_last: bool = False) -> pd.DataFrame:
    # Generate n_bars business days ending on end_date
    dates = pd.bdate_range(end=end_date, periods=n_bars, tz=IST)
    closes = np.linspace(base, base * 1.45, n_bars)
    opens = closes * 0.998
    highs = closes * 1.01
    lows = closes * 0.99
    vols = np.full(n_bars, 500_000, dtype="int64")
    if drop_last_low is not None:
        lows[-1] = drop_last_low
        closes[-1] = drop_last_low
    if zero_vol_last:
        vols[-1] = 0
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=dates)


def test_celery_beat_schedule_includes_forward_test_daily() -> None:
    sched = build_beat_schedule()
    assert "forward-test-daily" in sched
    entry = sched["forward-test-daily"]
    assert entry["task"] == "app.workers.tasks.scheduled_forward_test_daily"


def test_frozen_config_drift_blocks_execution(tmp_path: Path) -> None:
    cfg_copy = tmp_path / "frozen.json"
    cfg_data = json.loads(REAL_FROZEN_CFG.read_text(encoding="utf-8"))
    cfg_copy.write_text(json.dumps(cfg_data), encoding="utf-8")

    svc = ForwardTestService(config_path=cfg_copy, state_path=tmp_path / "ft_state.json")
    # Holiday check (2026-12-26 is Saturday)
    res_hol = svc.run_daily_step(date(2026, 12, 26))
    assert res_hol["status"] == "SKIPPED_HOLIDAY"

    # Tamper with frozen config
    cfg_data["ml_enabled"] = True
    cfg_copy.write_text(json.dumps(cfg_data), encoding="utf-8")
    res_drift = svc.run_daily_step(date(2026, 12, 24))
    assert res_drift["status"] == "BLOCKED_CONFIG_DRIFT"
    dash = svc.get_dashboard()
    assert dash["config_verification"]["drift_detected"] is True


def test_end_to_end_forward_pipeline_idempotency_costs_stop_and_restart(tmp_path: Path) -> None:
    state_file = tmp_path / "ft_state.json"
    d1 = date(2026, 12, 22)  # Tuesday (trading day)
    d2 = date(2026, 12, 23)  # Wednesday (trading day)
    d3 = date(2026, 12, 24)  # Thursday (trading day)

    def _loader(as_of: date):
        bench = _make_bull_history(as_of, n_bars=230, base=20000.0)
        # Drop low on d3 to trigger protective stop-loss for RELIANCE
        rel_drop = 50.0 if as_of == d3 else None
        eq = {
            "RELIANCE": _make_bull_history(as_of, n_bars=230, base=100.0, drop_last_low=rel_drop),
            "TCS": _make_bull_history(as_of, n_bars=230, base=200.0, zero_vol_last=(as_of >= d2)),
        }
        return bench, eq

    svc1 = ForwardTestService(config_path=REAL_FROZEN_CFG, state_path=state_file, data_loader=_loader)

    # Empty dashboard check
    empty_dash = svc1.get_dashboard()
    assert empty_dash["completed_trades"] == 0
    assert empty_dash["backtest_vs_forward_diff"] is None
    assert empty_dash["model_calibration"] is None

    # Day 1: Generates PENDING_NEXT_OPEN signals, 0 fills on same day
    r1 = svc1.run_daily_step(d1)
    assert r1["status"] == "EXECUTED"
    assert r1["fills_executed"] == 0
    assert r1["signals_generated"] == 2

    # Duplicate run prevention on Day 1
    r1_dup = svc1.run_daily_step(d1)
    assert r1_dup["status"] == "SKIPPED_DUPLICATE"

    # Day 2: RELIANCE fills at d2 open; TCS halted (vol=0) stays pending; incomplete trade NOT in completed_trades
    r2 = svc1.run_daily_step(d2)
    assert r2["status"] == "EXECUTED"
    assert r2["fills_executed"] == 1
    dash2 = svc1.get_dashboard()
    assert dash2["open_positions_count"] == 1
    assert dash2["completed_trades"] == 0

    # Simulate application restart: new ForwardTestService reading same state_file
    svc2 = ForwardTestService(config_path=REAL_FROZEN_CFG, state_path=state_file, data_loader=_loader)
    dash_restart = svc2.get_dashboard()
    assert dash_restart["open_positions_count"] == 1
    assert dash_restart["total_signals"] == 2

    # Day 3: RELIANCE hits protective stop-loss -> completed_trades == 1; TCS expires after 2 halted sessions
    r3 = svc2.run_daily_step(d3)
    assert r3["status"] == "EXECUTED"
    dash3 = svc2.get_dashboard()
    assert dash3["completed_trades"] == 1
    assert dash3["losing_trades"] == 1
    assert dash3["expired_signals"] == 1
    assert dash3["max_drawdown_pct"] > 0.0
    assert dash3["backtest_vs_forward_diff"] is not None
    assert dash3["auto_trading_enabled"] is False
    assert dash3["ml_enabled"] is False
    assert dash3["promotion_eligible"] is False


def test_unadjusted_split_jump_blocks_signal(tmp_path: Path) -> None:
    import sqlite3

    bhav_db = tmp_path / "bhav.sqlite"
    with sqlite3.connect(str(bhav_db)) as conn:
        conn.execute("CREATE TABLE eod_bars (symbol TEXT, trade_date TEXT, close REAL)")
        # Official exchange close is 50.0 while unadjusted/wrong feed has 100.0 (2:1 unadjusted split)
        conn.execute("INSERT INTO eod_bars VALUES ('BADSPLIT', '2026-12-24', 50.0)")
        conn.commit()

    from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore

    d1 = date(2026, 12, 24)
    eq = {
        "RELIANCE": _make_bull_history(d1, n_bars=230, base=100.0),
        "BADSPLIT": _make_bull_history(d1, n_bars=230, base=100.0),
    }
    flagged = ForwardTestService._detect_unadjusted_split_symbols(
        eq, d1, bhavcopy_store=NSEBhavcopyStore(db_path=bhav_db), check_bhavcopy=True, corp_actions_db=tmp_path / "none.sqlite"
    )
    assert "BADSPLIT" in flagged
    assert "bhavcopy_mismatch" in flagged["BADSPLIT"]
    assert "RELIANCE" not in flagged


def test_real_20pct_crash_flags_manual_review_and_allows_exit(tmp_path: Path) -> None:
    state_file = tmp_path / "ft_crash.json"
    d1 = date(2026, 12, 22)
    d2 = date(2026, 12, 23)
    d3 = date(2026, 12, 24)

    def _loader(as_of: date):
        bench = _make_bull_history(as_of, n_bars=230, base=1000.0)
        crash_df = _make_bull_history(as_of, n_bars=230, base=100.0)
        if as_of >= d2:
            # Real -20% market crash (no corporate action) on d2 -> drops below SMA50/SMA200
            crash_df.loc[crash_df.index[-1], ["open", "high", "low", "close"]] *= 0.80
        eq = {"CRASHSTK": crash_df}
        return bench, eq

    svc = ForwardTestService(config_path=REAL_FROZEN_CFG, state_path=state_file, data_loader=_loader)
    # Day 1: signal generated; Day 2: filled at open, then real -20% crash hits stop-loss -> must flag manual review and exit!
    svc.run_daily_step(d1)
    r2 = svc.run_daily_step(d2)
    assert r2["fills_executed"] == 2
    assert "CRASHSTK" in r2["manual_review_symbols"]
    assert "CRASHSTK" not in r2["blocked_split_symbols"]
    dash = svc.get_dashboard()
    assert dash["completed_trades"] == 1
    assert dash["manual_review_flags_count"] >= 1


def test_corp_actions_sub_133_split_blocks_ranking_and_holdings(tmp_path: Path) -> None:
    import sqlite3

    ca_db = tmp_path / "ca.sqlite"
    with sqlite3.connect(str(ca_db)) as conn:
        conn.execute(
            "CREATE TABLE corporate_actions_5y (symbol TEXT, ex_date TEXT, action_type TEXT, value REAL)"
        )
        # 1:5 bonus (ratio 1.20 < 1.33) on 2026-12-24
        conn.execute(
            "INSERT INTO corporate_actions_5y VALUES ('BONUSSYM', '2026-12-24', 'SPLIT', 1.20)"
        )
        conn.commit()

    d1 = date(2026, 12, 24)
    eq = {
        "RELIANCE": _make_bull_history(d1, n_bars=230, base=100.0),
        "BONUSSYM": _make_bull_history(d1, n_bars=230, base=100.0),
    }
    flagged = ForwardTestService._detect_unadjusted_split_symbols(
        eq, d1, check_bhavcopy=False, corp_actions_db=ca_db
    )
    assert "BONUSSYM" in flagged
    assert "1.2" in flagged["BONUSSYM"]
    assert "RELIANCE" not in flagged


def test_no_negative_cash_in_forward_paper_trading(tmp_path: Path) -> None:
    state_file = tmp_path / "ft_cash.json"
    d1 = date(2026, 12, 23)
    d2 = date(2026, 12, 24)

    def _loader(as_of: date):
        bench = _make_bull_history(as_of, n_bars=230, base=1000.0)
        eq = {
            f"SYM{i}": _make_bull_history(as_of, n_bars=230, base=100.0 + i)
            for i in range(10)
        }
        return bench, eq

    svc = ForwardTestService(config_path=REAL_FROZEN_CFG, state_path=state_file, data_loader=_loader)
    r1 = svc.run_daily_step(d1)
    assert r1["signals_generated"] == 10
    r2 = svc.run_daily_step(d2)
    assert r2["fills_executed"] == 10
    state = svc._load_state()
    deployed = sum(
        float(p["position_size_inr"]) + float(p["entry_cost_inr"])
        for p in state["open_positions"].values()
    )
    assert deployed <= float(state["capital"]) + 1e-6
