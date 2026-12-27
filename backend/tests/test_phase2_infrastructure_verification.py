"""Phase 2 Verification Tests: Backtesting, Liquidity/Halts, Costs, Lookahead & Screener/Detail Parity."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine
from app.engines.data_ingestion.universe import UniverseInstrument
from app.engines.data_ingestion.validator import ValidationReport
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType
from app.services.signal_service import SignalService

IST = ZoneInfo("Asia/Kolkata")


def _make_enriched_df(n: int = 80, base: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-01", periods=n, tz=IST)
    closes = np.linspace(base, base + 15.0, n)
    df = pd.DataFrame(
        {
            "open": closes - 0.3,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": np.full(n, 500_000, dtype="int64"),
        },
        index=idx,
    )
    return TechnicalAnalysisEngine().compute_dataframe(df)


def test_backtester_enforces_next_open_and_no_future_leakage() -> None:
    bt = BacktestingEngine()
    enriched = _make_enriched_df(60)
    sigs = pd.Series(0, index=enriched.index)
    sigs.iloc[30] = 1

    with pytest.raises(ValueError, match="execute_next_open=True"):
        bt.run_signal_series_backtest(enriched, sigs, "NoSameBar", execute_next_open=False)

    sim = bt.run_signal_series_backtest(enriched, sigs, "CausalTest", horizon="swing")
    assert sim["total_trades"] == 1
    trade = sim["trades"][0]
    assert trade.entry_time == str(enriched.index[31])
    assert np.isclose(trade.entry_price, round(float(enriched["open"].iloc[31]), 2))


def test_backtester_trading_halt_and_circuit_lock() -> None:
    bt = BacktestingEngine()
    enriched = _make_enriched_df(60)
    sigs = pd.Series(0, index=enriched.index)
    sigs.iloc[30] = 1

    # Bar 31 has 0 volume (trading halt) -> entry at bar 31 must be skipped
    halted = enriched.copy()
    halted.iloc[31, halted.columns.get_loc("volume")] = 0
    sim_halt = bt.run_signal_series_backtest(halted, sigs, "HaltTest", horizon="swing")
    assert sim_halt["total_trades"] == 0

    # Bar 31 is locked at +20% upper circuit (high == low) -> entry skipped
    circ = enriched.copy()
    prev_c = float(circ["close"].iloc[30])
    lock_px = prev_c * 1.20
    for c in ("open", "high", "low", "close"):
        circ.iloc[31, circ.columns.get_loc(c)] = lock_px
    sim_circ = bt.run_signal_series_backtest(
        circ, sigs, "CircuitTest", horizon="swing", circuit_limit_pct=0.20
    )
    assert sim_circ["total_trades"] == 0


def test_backtester_partial_fill_liquidity_cap() -> None:
    bt = BacktestingEngine()
    enriched = _make_enriched_df(60, base=100.0)
    # Low volume (2,000 shares/day -> 5% cap = 100 shares, well below 20% capital cap = 2,000 shares)
    enriched["volume"] = 2_000
    sigs = pd.Series(0, index=enriched.index)
    sigs.iloc[30] = 1

    sim = bt.run_signal_series_backtest(
        enriched, sigs, "LiquidityCap", horizon="swing", max_volume_participation=0.05
    )
    assert sim["total_trades"] == 1
    t = sim["trades"][0]
    assert t.partial_fill is True
    assert t.quantity == 100
    assert t.requested_quantity > 100


def test_backtester_executable_prices_handle_split_during_open_trade() -> None:
    bt = BacktestingEngine()
    enriched = _make_enriched_df(60, base=200.0)
    # Executable prices match adjusted before bar 33, then undergo 2:1 split at bar 33
    enriched["exec_open"] = enriched["open"]
    enriched["exec_high"] = enriched["high"]
    enriched["exec_low"] = enriched["low"]
    enriched["exec_close"] = enriched["close"]
    enriched["split_factor"] = 0.0
    enriched.iloc[33, enriched.columns.get_loc("split_factor")] = 2.0
    for c in ("exec_open", "exec_high", "exec_low", "exec_close"):
        enriched.iloc[33:, enriched.columns.get_loc(c)] *= 0.5

    sigs = pd.Series(0, index=enriched.index)
    sigs.iloc[30] = 1
    sim = bt.run_signal_series_backtest(
        enriched, sigs, "SplitExecTest", horizon="swing", use_executable_prices=True, max_holding_bars=5
    )
    assert sim["total_trades"] == 1
    t = sim["trades"][0]
    # Trade should NOT suffer a fake -50% split crash
    assert t.return_pct > -10.0


def test_indian_transaction_costs_delivery_vs_intraday() -> None:
    calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    notional = 100_000.0
    buy_del = calc.calculate_leg("BUY", 1000.0, 100, is_opening=True, mode="DELIVERY")
    sell_del = calc.calculate_leg("SELL", 1000.0, 100, is_opening=False, mode="DELIVERY")

    assert buy_del.brokerage_inr == 0.0
    assert np.isclose(buy_del.stt_inr, notional * 0.001)
    assert np.isclose(buy_del.stamp_duty_inr, notional * 0.00015)
    assert np.isclose(buy_del.exchange_charges_inr, round(notional * 0.0000297, 2))
    assert np.isclose(buy_del.sebi_charges_inr, round(notional * 0.000001, 2))
    assert buy_del.dp_charges_inr == 0.0
    assert np.isclose(sell_del.dp_charges_inr, 15.93)

    buy_intra = calc.calculate_leg("BUY", 1000.0, 100, is_opening=True, mode="INTRADAY")
    sell_intra = calc.calculate_leg("SELL", 1000.0, 100, is_opening=False, mode="INTRADAY")
    assert buy_intra.brokerage_inr == 20.0  # min(20, 100k * 0.03% = 30)
    assert buy_intra.stt_inr == 0.0
    assert np.isclose(sell_intra.stt_inr, notional * 0.00025)
    assert sell_intra.dp_charges_inr == 0.0


class _MockDataEngine:
    supports_live_batch_fetch = False
    last_fetch_meta: dict = {}

    def __init__(self, stock_df: pd.DataFrame, nifty_df: pd.DataFrame) -> None:
        from app.engines.data_ingestion.resampler import MultiTimeframeResampler
        self.stock_df = stock_df
        self.nifty_df = nifty_df
        self.resampler = MultiTimeframeResampler()
        self.inst = UniverseInstrument(
            symbol="RELIANCE",
            yahoo_symbol="RELIANCE.NS",
            name="Reliance Industries Ltd",
            exchange="NSE",
            sector="Energy",
            index_memberships=("NIFTY50", "NIFTY500"),
            market_cap_tier="LARGE_CAP",
        )
        self.registry = SimpleNamespace(
            get=lambda sym, exch="NSE": self.inst,
            list_all=lambda exchange=None, index_filter=None: [self.inst],
        )

    def get_instrument_meta(self, symbol: str, exchange: str = "NSE") -> UniverseInstrument:
        return self.inst

    def fetch_ohlcv(self, symbol: str, timeframe: str = "1d", exchange: str = "NSE", **kwargs) -> ValidationReport:
        df = self.nifty_df if symbol.upper() == "NIFTY50" else self.stock_df
        return ValidationReport(
            passed=True,
            cleaned_df=df.copy(),
            is_stale=False,
            allow_signal_generation=True,
            source_provider="mock",
            freshness_status="HISTORICAL_EOD",
        )

    def fetch_batch_ohlcv(self, items, timeframe: str = "1d", **kwargs):
        return {
            (sym, exch): self.fetch_ohlcv(sym, timeframe=timeframe, exchange=exch)
            for sym, exch in items
        }


def test_screener_and_stock_detail_consistency(tmp_path) -> None:
    idx = pd.bdate_range("2024-01-01", periods=280, tz=IST)
    closes = np.linspace(1000.0, 1300.0, 280)
    stock_df = pd.DataFrame(
        {
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(280, 1_000_000, dtype="int64"),
        },
        index=idx,
    )
    nifty_df = stock_df.copy()
    nifty_df["close"] = np.linspace(20000.0, 22000.0, 280)

    mock_de = _MockDataEngine(stock_df, nifty_df)
    svc = SignalService()
    svc.data_engine = mock_de  # type: ignore[assignment]

    # Isolate arbiter state in memory
    from app.engines.arbitration.arbiter import SignalArbiter

    class _NullStore:
        def read(self, *args, **kwargs):
            return {}
        def write(self, *args, **kwargs):
            return None

    svc.arbiter = SignalArbiter(state_store=_NullStore())

    detail = asyncio.run(
        svc.analyze_stock(
            db=None,  # type: ignore[arg-type]
            symbol="RELIANCE",
            horizon=HorizonType.SWING,
            timeframe="1d",
            exchange="NSE",
            include_backtest=False,
            enforce_freshness=False,
            persist_signal=False,
        )
    )

    # Fresh arbiter with identical initial state for screener
    svc.arbiter = SignalArbiter(state_store=_NullStore())
    screener = asyncio.run(
        svc.run_screener(
            horizon=HorizonType.SWING,
            universe="CUSTOM",
            custom_symbols=["RELIANCE"],
            limit=10,
        )
    )

    assert len(screener.items) == 1
    item = screener.items[0]
    sig = detail.signal

    assert item.strategy_name == (sig.strategy_id or sig.strategy_name)
    assert item.action == sig.action
    assert item.entry_price == sig.risk_plan.entry_price
    assert item.stop_loss == sig.risk_plan.stop_loss
    assert item.target_1 == sig.risk_plan.target_1
    assert item.risk_reward_ratio == sig.risk_plan.risk_reward_ratio
    assert item.last_data_update == sig.last_data_update
    assert item.regime == sig.regime
    assert item.decision_tier == sig.decision_tier
