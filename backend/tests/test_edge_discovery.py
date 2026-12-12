"""Tests for the edge-discovery diagnostics harness.

The harness is measurement code, so the tests protect the two things that would make its
numbers wrong: the simulator must stay causal and must agree with the production backtest
engine, and the statistics helpers must not silently mis-report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (BACKEND_ROOT, BACKEND_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.engines.backtesting.engine import BacktestingEngine  # noqa: E402
from edge_discovery import (  # noqa: E402
    DiagTrade,
    Entry,
    ExitConfig,
    bootstrap_ci,
    fold_labels,
    psi,
    segment_metrics,
    simulate,
    tercile,
    wilson_interval,
)


def _bars(rows, start="2024-01-01") -> pd.DataFrame:
    # The simulator refuses frames shorter than 40 bars (same floor as the engine), so pad
    # the scenario with flat bars at the end; entry indices in the tests stay valid.
    rows = list(rows)
    last = rows[-1][3]
    while len(rows) < 45:
        rows.append((last, last * 1.001, last * 0.999, last, 1e6))
    idx = pd.bdate_range(start, periods=len(rows))
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)
    df["atr_14"] = 1.0
    df["ema_20"] = df["close"]
    df["ema_50"] = df["close"]
    df["ema_200"] = df["close"]
    df["relative_volume"] = 1.0
    return df


def _entry(entry_idx: int, side: str = "BUY", atr: float = 1.0, **kw) -> Entry:
    base = dict(
        symbol="TEST",
        horizon="short_term",
        strategy="TEST_STRAT",
        side=side,
        signal_date="2024-01-01",
        signal_idx=entry_idx - 1,
        entry_idx=entry_idx,
        entry_type="BREAKOUT",
        regime="TRENDING_BULLISH",
        trend_state="UPTREND",
        atr=atr,
        atr_pct=1.0,
        close=100.0,
        stop_distance_pct=atr * 1.8,
        planned_rr=1.5,
        plan_stop=0.0,
        plan_target=0.0,
        ml_prob=0.4,
        blocked_stage=None,
        action=side,
        htf_bias="BULLISH" if side == "BUY" else "BEARISH",
        weekday="Monday",
    )
    base.update(kw)
    return Entry(**base)


def test_entry_fills_at_next_bar_open_not_signal_close():
    df = _bars(
        [
            (100, 100, 100, 100, 1e6),
            (100, 100, 100, 100, 1e6),
            (105, 106, 104, 105, 1e6),  # entry bar: open 105
            (105, 106, 104, 105, 1e6),
        ]
    )
    trades = simulate(df, [_entry(2)], ExitConfig(name="t", target_pct=0.5, max_holding_bars=1))
    assert len(trades) == 1
    assert trades[0].entry_price == pytest.approx(105.0)


def test_target_hit_is_recorded_with_positive_return():
    df = _bars(
        [
            (100, 100, 100, 100, 1e6),
            (100, 100, 100, 100, 1e6),
            (100, 101, 99, 100, 1e6),
            (100, 103, 100, 102, 1e6),  # target 102.5 reached
        ]
    )
    trades = simulate(df, [_entry(2)], ExitConfig(name="t", target_pct=0.025, max_holding_bars=5))
    assert trades[0].exit_reason == "TARGET_HIT"
    assert trades[0].return_pct > 0
    assert trades[0].exit_price == pytest.approx(102.5)


def test_stop_loss_uses_atr_multiple():
    df = _bars(
        [
            (100, 100, 100, 100, 1e6),
            (100, 100, 100, 100, 1e6),
            (100, 100.5, 99.5, 100, 1e6),
            (100, 100, 97.5, 98, 1e6),  # stop = 100 - 1.8 = 98.2
        ]
    )
    trades = simulate(df, [_entry(2)], ExitConfig(name="t", target_pct=0.10, max_holding_bars=5))
    assert trades[0].exit_reason == "STOP_LOSS"
    assert trades[0].exit_price == pytest.approx(98.2)
    assert trades[0].return_pct < 0


def test_gap_through_stop_fills_at_the_open():
    df = _bars(
        [
            (100, 100, 100, 100, 1e6),
            (100, 100, 100, 100, 1e6),
            (100, 100.5, 99.5, 100, 1e6),
            (95, 96, 94, 95, 1e6),  # gaps below the 98.2 stop
        ]
    )
    trades = simulate(df, [_entry(2)], ExitConfig(name="t", target_pct=0.10, max_holding_bars=5))
    assert trades[0].exit_reason == "GAP_THROUGH_STOP"
    assert trades[0].exit_price == pytest.approx(95.0)


def test_time_stop_closes_after_max_holding_bars():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 12
    trades = simulate(_bars(rows), [_entry(2)], ExitConfig(name="t", target_pct=0.5, max_holding_bars=3))
    assert trades[0].exit_reason == "TIME_STOP"
    assert trades[0].holding_bars == 3


def test_no_overlapping_positions_in_one_sleeve():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 20
    entries = [_entry(2), _entry(3), _entry(4), _entry(12)]
    trades = simulate(_bars(rows), entries, ExitConfig(name="t", target_pct=0.5, max_holding_bars=5))
    assert len(trades) == 2  # 2,3,4 overlap the first trade; 12 is free again
    assert trades[0].entry_time < trades[1].entry_time


def test_r_multiple_target_uses_the_stop_distance():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 12
    cfg = ExitConfig(name="t", target_mode="r", target_r=2.0, max_holding_bars=5)
    trades = simulate(_bars(rows), [_entry(2, atr=1.0)], cfg)
    # stop distance 1.8 -> 2R target is 3.6 above entry, never reached in a flat market
    assert trades[0].exit_reason == "TIME_STOP"


def test_trailing_stop_never_loosens():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 3 + [(100, 110, 100, 109, 1e6)] + [(109, 109.5, 108.5, 109, 1e6)] * 8
    cfg = ExitConfig(name="t", target_mode="none", trail_atr_mult=1.5, max_holding_bars=10)
    trades = simulate(_bars(rows), [_entry(2)], cfg)
    assert trades[0].exit_reason in ("STOP_LOSS", "TIME_STOP")
    assert trades[0].exit_price >= 100.0  # trail ratcheted above entry after the rally


def test_plan_mode_uses_the_risk_plan_levels():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 2 + [(100, 101, 99.5, 100.5, 1e6)] + [(100, 102.5, 99.5, 102, 1e6)] + [(100, 100.5, 99.5, 100, 1e6)] * 6
    entry = _entry(2, atr=1.0, plan_stop=98.0, plan_target=102.0)
    trades = simulate(_bars(rows), [entry], ExitConfig(name="plan", target_mode="plan", max_holding_bars=5))
    assert trades[0].exit_reason == "TARGET_HIT"
    assert trades[0].exit_price == pytest.approx(102.0)


def test_plan_mode_falls_back_to_atr_when_levels_are_missing():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 12
    trades = simulate(_bars(rows), [_entry(2, atr=1.0)], ExitConfig(name="plan", target_mode="plan", max_holding_bars=3))
    assert trades[0].exit_reason == "TIME_STOP"


def test_break_even_stop_moves_the_exit_to_entry():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 2 + [(100, 102, 99.9, 101.9, 1e6)] + [(101, 101, 99.5, 99.6, 1e6)] + [(100, 100.5, 99.5, 100, 1e6)] * 6
    cfg = ExitConfig(name="be", target_mode="r", target_r=3.0, break_even_at_r=1.0, max_holding_bars=8)
    trades = simulate(_bars(rows), [_entry(2, atr=1.0)], cfg)
    assert trades[0].exit_reason == "STOP_LOSS"
    assert trades[0].exit_price == pytest.approx(100.0)  # stop moved to entry after +1R


def test_excursions_have_the_expected_sign():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 2 + [(100, 104, 97, 100, 1e6)] + [(100, 100.5, 99.5, 100, 1e6)] * 4
    trades = simulate(_bars(rows), [_entry(2)], ExitConfig(name="t", target_pct=0.5, max_holding_bars=3))
    t = trades[0]
    assert t.mfe_pct == pytest.approx(4.0)
    assert t.mae_pct == pytest.approx(-3.0)


def test_zero_cost_scale_improves_return_and_costs_are_additive():
    rows = [(100, 100.5, 99.5, 100, 1e6)] * 12
    free = simulate(_bars(rows), [_entry(2)], ExitConfig(name="free", target_pct=0.5, max_holding_bars=3, cost_scale=0.0))
    paid = simulate(_bars(rows), [_entry(2)], ExitConfig(name="paid", target_pct=0.5, max_holding_bars=3))
    assert free[0].return_pct > paid[0].return_pct
    assert free[0].execution_cost_inr == 0.0
    assert paid[0].execution_cost_inr > 0.0


def test_simulator_matches_the_production_engine():
    """Same bars, same signal, same costs: the two trade lists must agree."""
    rng = np.random.default_rng(11)
    n = 90
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.012, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.004, n)))
    df = _bars(list(zip(open_, high, low, close, np.full(n, 5e6))))
    df["atr_14"] = (df["high"] - df["low"]).rolling(14, min_periods=1).mean().bfill()

    signals = pd.Series(0, index=df.index, dtype=int)
    signals.iloc[30] = 1
    signals.iloc[60] = -1

    engine = BacktestingEngine().run_signal_series_backtest(
        enriched=df,
        signals=signals,
        strategy_name="X",
        target_return_pct=0.025,
        atr_stop_mult=1.8,
        max_holding_bars=7,
        horizon="short_term",
    )
    entries = [
        _entry(31, atr=float(df["atr_14"].iloc[30]), stop_distance_pct=1.8 * float(df["atr_14"].iloc[30]) / float(df["close"].iloc[30]) * 100),
        _entry(61, side="SELL", atr=float(df["atr_14"].iloc[60]), stop_distance_pct=1.8 * float(df["atr_14"].iloc[60]) / float(df["close"].iloc[60]) * 100),
    ]
    mine = simulate(df, entries, ExitConfig(name="base", target_pct=0.025, max_holding_bars=7))

    assert len(mine) == len(engine["trades"])
    for a, b in zip(mine, engine["trades"]):
        assert a.entry_price == pytest.approx(b.entry_price, abs=0.01)
        assert a.exit_price == pytest.approx(b.exit_price, abs=0.01)
        assert a.exit_reason == b.exit_reason
        assert a.return_pct == pytest.approx(b.return_pct, abs=0.05)


def _engine_frame(n: int = 70):
    rows = [(100, 100.5, 99.5, 100, 1e6)] * n
    df = _bars(rows)
    df["atr_14"] = 1.0
    return df


def test_engine_exits_at_the_per_trade_plan_target():
    df = _engine_frame()
    df.iloc[31, df.columns.get_loc("high")] = 103.0
    signals = pd.Series(0, index=df.index, dtype=int)
    signals.iloc[30] = 1
    targets = pd.Series(np.nan, index=df.index, dtype=float)
    targets.iloc[30] = 102.0

    sim = BacktestingEngine().run_signal_series_backtest(
        enriched=df, signals=signals, strategy_name="X", target_return_pct=0.025,
        atr_stop_mult=1.8, max_holding_bars=7, horizon="short_term", target_prices=targets,
    )
    assert sim["trades"][0].exit_reason == "TARGET_HIT"
    assert sim["trades"][0].exit_price == pytest.approx(102.0)


def test_engine_ignores_a_plan_target_on_the_wrong_side():
    df = _engine_frame()
    signals = pd.Series(0, index=df.index, dtype=int)
    signals.iloc[30] = 1
    targets = pd.Series(np.nan, index=df.index, dtype=float)
    targets.iloc[30] = 99.0  # below the fill: invalid for a long, must fall back to 2.5%

    sim = BacktestingEngine().run_signal_series_backtest(
        enriched=df, signals=signals, strategy_name="X", target_return_pct=0.025,
        atr_stop_mult=1.8, max_holding_bars=7, horizon="short_term", target_prices=targets,
    )
    assert sim["trades"][0].exit_reason == "TIME_STOP"


def _trade(ret: float, **kw) -> DiagTrade:
    base = dict(
        symbol="TEST", horizon="short_term", strategy="S", side="BUY",
        signal_date="2024-01-01", entry_time="2024-01-02", exit_time="2024-01-05",
        entry_price=100.0, exit_price=100.0,
        quantity=10, pnl=ret * 1000.0, return_pct=ret, exit_reason="TARGET_HIT",
        regime="TRENDING_BULLISH", trend_state="UPTREND", entry_type="BREAKOUT",
        holding_bars=3, mfe_pct=2.0, mae_pct=-1.0, stop_distance_pct=2.0, planned_rr=1.0,
        r_multiple=ret / 2.0, execution_cost_inr=100.0, cost_bps=30.0, ml_prob=0.4,
        atr_pct=1.5, weekday="Tuesday",
    )
    base.update(kw)
    return DiagTrade(**base)


def test_segment_metrics_are_net_of_cost_and_correct():
    trades = [_trade(2.0), _trade(2.0), _trade(-1.0), _trade(-1.0)]
    m = segment_metrics(trades)
    assert m["trades"] == 4
    assert m["win_rate_pct"] == 50.0
    assert m["expectancy_pct"] == pytest.approx(0.5)
    assert m["profit_factor"] == pytest.approx(2.0)
    assert m["avg_win_pct"] == pytest.approx(2.0)
    assert m["avg_loss_pct"] == pytest.approx(1.0)
    assert m["significant"] is False


def test_segment_metrics_flags_small_samples():
    assert segment_metrics([_trade(1.0)] * 29)["significant"] is False
    assert segment_metrics([_trade(1.0)] * 30)["significant"] is True


def test_wilson_interval_brackets_the_point_estimate():
    lo, hi = wilson_interval(60, 100)
    assert lo < 60.0 < hi
    assert 0.0 <= lo <= 100.0 and 0.0 <= hi <= 100.0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_bootstrap_ci_brackets_the_mean():
    ci = bootstrap_ci([1.0] * 50)
    assert ci["lo"] == pytest.approx(1.0)
    assert ci["hi"] == pytest.approx(1.0)
    noisy = bootstrap_ci(list(np.linspace(-2, 2, 100)))
    assert noisy["lo"] < noisy["mean"] < noisy["hi"]


def test_tercile_buckets_are_ordered():
    cut = tercile(list(range(100)))
    assert cut(1) == "LOW"
    assert cut(50) == "MID"
    assert cut(99) == "HIGH"


def test_fold_labels_are_chronological_and_complete():
    dates = [str(d.date()) for d in pd.bdate_range("2024-01-01", periods=90)]
    label = fold_labels(dates, folds=3)
    labels = [label(d) for d in dates]
    assert labels[0] == "F1"
    assert labels[-1] == "F3"
    assert labels == sorted(labels)
    assert set(labels) == {"F1", "F2", "F3"}


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 500)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-6)
    assert psi(a, rng.normal(5, 1, 500)) > 0.2


def test_write_cache_creates_missing_parent_directories(tmp_path):
    """The documented ``--cache docs/...`` path must work when run from ``backend/``."""
    from edge_discovery import write_cache

    target = tmp_path / "nested" / "docs" / ".cache_edge_discovery.json"
    assert not target.parent.exists()
    written = write_cache(str(target), {"entries": []})
    assert written == target
    assert json.loads(target.read_text(encoding="utf-8")) == {"entries": []}
