"""Tests for Watchlists, Saved Screeners, Paper Portfolio Ledger & Comprehensive Backtest Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.engines.backtesting.engine import BacktestingEngine
from app.schemas.signal import HorizonType
from app.schemas.terminal import (
    PaperTradeCloseRequest,
    PaperTradeOpenRequest,
    SavedScreenerCreateRequest,
)
from app.services.portfolio_service import PortfolioStateService


def _ohlcv_history(bars: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-07-01", periods=bars, freq="B", tz="UTC")
    closes = 1000.0 * np.cumprod(1.0 + rng.normal(0.0012, 0.012, size=bars))
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=bars)))
    vols = rng.integers(500_000, 2_500_000, size=bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_comprehensive_backtest_computes_sortino_expectancy_and_breakdowns() -> None:
    df = _ohlcv_history(200)
    bt = BacktestingEngine()
    res = bt.run_comprehensive_backtest(df, symbol="RELIANCE", horizon="short_term")

    assert res["bars_evaluated"] == 200
    assert "sortino_ratio" in res
    assert "expectancy_pct" in res
    assert "avg_return_pct" in res
    assert "avg_loss_pct" in res
    assert isinstance(res["monthly_performance"], list)
    assert isinstance(res["strategy_performance"], list)
    assert isinstance(res["regime_performance"], list)


def test_portfolio_state_honest_empty_paper_ledger_and_lifecycle(tmp_path: Path) -> None:
    svc = PortfolioStateService(state_path=tmp_path / "terminal_state.json")

    # Must start completely free of fabricated closed trades or fictional profits
    empty_perf = svc.compute_paper_performance()
    assert empty_perf.total_trades == 0
    assert empty_perf.win_rate_pct == 0.0
    assert empty_perf.total_return_pct == 0.0
    assert empty_perf.monthly_performance == []

    # Watchlist & saved stock persistence
    wl = svc.create_watchlist("Momentum Leaders")
    assert wl.name == "Momentum Leaders"
    saved_req = SavedScreenerCreateRequest(name="Short-Term IT", filters={"sector": "IT", "min_rr": 2.0})
    saved = svc.save_screener(saved_req)
    assert len(svc.list_saved_screeners()) == 1
    assert len(svc.delete_saved_screener(saved.id)) == 0

    # Open two paper trades & close them to verify real computed metrics
    t1 = svc.open_paper_trade(
        PaperTradeOpenRequest(
            symbol="RELIANCE",
            exchange="NSE",
            side="BUY",
            horizon=HorizonType.SHORT_TERM,
            strategy_name="DailyBOSRetestStrategy",
            entry_price=2500.0,
            quantity=10,
            stop_loss=2450.0,
            target_1=2600.0,
        ),
        regime="STRONG_BULLISH_TREND",
    )
    assert t1.status == "OPEN"
    assert t1.allocated_capital_inr == 25000.0
    assert t1.risk_to_stop_inr == 500.0

    view_open = svc.get_portfolio_view()
    assert view_open["exposure"].open_positions_count == 1
    assert view_open["exposure"].invested_capital_inr == 25000.0

    c1 = svc.close_paper_trade(t1.trade_id, PaperTradeCloseRequest(exit_price=2600.0))
    assert c1.status == "CLOSED"
    assert c1.gross_pnl_inr == 1000.0
    assert c1.total_execution_cost_inr > 0
    assert c1.realized_pnl_inr == round(c1.gross_pnl_inr - c1.total_execution_cost_inr, 2)
    assert 0.0 < (c1.return_pct or 0.0) < 4.0

    t2 = svc.open_paper_trade(
        PaperTradeOpenRequest(
            symbol="TCS",
            exchange="NSE",
            side="BUY",
            horizon=HorizonType.SHORT_TERM,
            strategy_name="EMA20PullbackStrategy",
            entry_price=4000.0,
            quantity=5,
            stop_loss=3920.0,
            target_1=4160.0,
        ),
        regime="SIDEWAYS_MARKET",
    )
    c2 = svc.close_paper_trade(t2.trade_id, PaperTradeCloseRequest(exit_price=3920.0))
    assert c2.gross_pnl_inr == -400.0
    assert c2.total_execution_cost_inr > 0
    assert c2.realized_pnl_inr == round(c2.gross_pnl_inr - c2.total_execution_cost_inr, 2)
    assert (c2.return_pct or 0.0) < -2.0

    perf = svc.compute_paper_performance()
    assert perf.total_trades == 2
    assert perf.win_rate_pct == 50.0
    assert 1.5 < perf.profit_factor < 2.5
    assert 0.5 < perf.expectancy_pct < 1.0
    assert perf.total_execution_costs_inr > 0
    assert len(perf.strategy_performance) == 2
    assert len(perf.regime_performance) == 2
