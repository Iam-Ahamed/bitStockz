"""Tests for Phase 5/6 additions: new strategy families, EV ranking, portfolio
constraints, scanner presets, hysteresis settings, arbiter shared state and the
deflated-Sharpe / Monte-Carlo reporting additions."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from app.engines.arbitration.arbiter import SignalArbiter
from app.engines.arbitration.hysteresis import HysteresisPolicy
from app.engines.backtesting.walkforward_report import WalkForwardComparisonRunner
from app.engines.screener.portfolio_constraints import apply_portfolio_constraints
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.registry import StrategyRegistry
from app.engines.strategies.short_term import (
    DeliverySpikeStrategy,
    GapFillStrategy,
    Rsi2MeanReversionStrategy,
)
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType, SignalAction
from app.services.signal_service import resolve_scanner_preset


def _ohlcv_df(closes: np.ndarray, opens: Optional[np.ndarray] = None, volumes=None) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range("2025-01-01", periods=n, freq="B", tz="UTC")
    o = opens if opens is not None else closes * 0.999
    return pd.DataFrame(
        {
            "open": o,
            "high": np.maximum(o, closes) * 1.01,
            "low": np.minimum(o, closes) * 0.99,
            "close": closes,
            "volume": volumes if volumes is not None else np.full(n, 1_000_000.0),
        },
        index=idx,
    )


def _ctx(df: pd.DataFrame, regime: str = "SIDEWAYS_MARKET", htf: str = "NEUTRAL") -> StrategyContext:
    tech = TechnicalAnalysisEngine()
    enriched = tech.compute_dataframe(df, benchmark_df=df)
    return StrategyContext(
        symbol="TEST",
        timeframe="1d",
        enriched_df=enriched,
        technical=tech.summarize(enriched),
        price_action={},
        smc={},
        ict={},
        htf_bias=htf,
        horizon="short_term",
        market_regime=regime,
    )


# ------------------------------------------------------------------ Phase 4 strategies


def test_new_phase4_strategies_registered_in_short_term() -> None:
    names = StrategyRegistry().list_strategy_names(horizon="short_term")
    for expected in ("ST_RSI2_MEAN_REVERSION", "ST_DELIVERY_SPIKE", "ST_GAP_FILL"):
        assert expected in names


def test_rsi2_mean_reversion_only_fires_in_range_regimes() -> None:
    # Sharp V-shaped closes produce RSI(2) extremes at the tail.
    closes = np.concatenate([np.linspace(100, 200, 60), np.linspace(200, 120, 10), np.linspace(120, 150, 30)])
    df = _ohlcv_df(closes)
    strat = Rsi2MeanReversionStrategy()
    ctx_range = _ctx(df, regime="SIDEWAYS_MARKET")
    ctx_trend = _ctx(df, regime="STRONG_BULLISH_TREND", htf="BULLISH")
    # The regime gate itself must reject trending regimes with aligned HTF bias.
    assert strat._regime_ok(ctx_range) is True
    assert strat._regime_ok(ctx_trend) is False
    assert strat.evaluate(ctx_trend) is None
    sigs = strat.signal_series(ctx_range)
    assert set(sigs.unique()).issubset({-1, 0, 1})


def test_delivery_spike_requires_delivery_column() -> None:
    strat = DeliverySpikeStrategy()
    df = _ohlcv_df(np.linspace(100, 130, 80))
    ctx = _ctx(df)
    assert strat.signal_series(ctx).abs().sum() == 0  # no delivery_pct -> no signals


def test_delivery_spike_fires_on_zscore_extreme() -> None:
    n = 80
    closes = np.linspace(100, 140, n)
    df = _ohlcv_df(closes)
    rng = np.random.default_rng(1)
    dp = rng.normal(45.0, 3.0, n)
    dp[-1] = 70.0  # extreme delivery spike on the last bar
    df["delivery_pct"] = dp
    df.loc[df.index[-1], "close"] = df["close"].iloc[-1] * 1.02
    df.loc[df.index[-1], "open"] = df["close"].iloc[-2]
    ctx = _ctx(df)
    sigs = DeliverySpikeStrategy().signal_series(ctx)
    assert int(sigs.iloc[-1]) == 1


def test_gap_fill_fades_large_overnight_gap() -> None:
    closes = np.full(60, 100.0)
    opens = closes.copy()
    # Last bar: big gap up at open, still trading above prior close.
    opens[-1] = 103.0
    closes[-1] = 102.5
    df = _ohlcv_df(closes, opens=opens)
    df.loc[df.index[-1], "high"] = 103.5
    df.loc[df.index[-1], "low"] = 102.0
    ctx = _ctx(df)
    sigs = GapFillStrategy().signal_series(ctx)
    assert int(sigs.iloc[-1]) == -1  # fade the up-gap


# ------------------------------------------------------------------ Phase 5 EV & constraints


def _fake_item(symbol: str, sector: str, action: SignalAction, score: float = 50.0):
    return SimpleNamespace(symbol=symbol, sector=sector, action=action, ranking_score=score)


def test_portfolio_constraints_cap_directional_signals_and_sector() -> None:
    items = [_fake_item(f"S{i}", "Banking" if i < 8 else "IT", SignalAction.BUY) for i in range(30)]
    out = apply_portfolio_constraints(items, max_concurrent=5, max_per_sector=3, max_capital_at_risk_pct=100.0)
    directional = [i for i in out if i.action == SignalAction.BUY]
    assert len(directional) == 5
    banking = [i for i in directional if i.sector == "Banking"]
    assert len(banking) == 3


def test_portfolio_constraints_capital_at_risk_budget() -> None:
    items = [_fake_item(f"S{i}", f"SEC{i}", SignalAction.SELL) for i in range(30)]
    # 1% per trade, 3% budget -> at most 3 directional signals.
    out = apply_portfolio_constraints(
        items, max_concurrent=30, max_per_sector=30, max_capital_at_risk_pct=3.0, risk_per_trade_pct=1.0
    )
    assert len([i for i in out if i.action == SignalAction.SELL]) == 3


def test_ranking_engine_reports_expected_value() -> None:
    eng = RiskAdjustedRankingEngine()
    res = eng.score(
        action=SignalAction.BUY,
        regime="SIDEWAYS_MARKET",
        technical={"close": 100.0, "rsi_14": 50.0, "relative_volume": 1.2, "atr_pct": 1.5, "rs_vs_nifty_roc_10": 0.0},
        price_action={},
        smc={},
        mtf={"mtf_score": 10.0},
        ml={"production_ready": True, "bullish_probability": 0.62, "prob_target1_before_sl": 0.55, "prediction_uncertainty": 0.3},
        selected_strategy=None,
        expected_return_pct=2.5,
        risk_reward_ratio=2.0,
        avg_daily_turnover_cr=50.0,
    )
    assert res.expected_value_pct is not None
    # p=0.55, reward=2.5%, risk=1.25%, cost=0.20% -> 0.55*2.5 - 0.45*1.25 - 0.20 = 0.6125
    assert res.expected_value_pct == pytest.approx(0.6125, abs=0.01)


def test_scanner_presets_resolve_filters() -> None:
    base = dict(
        horizon=None,
        action_filter=None,
        regime_filter=None,
        min_expected_return=None,
        min_rr=None,
        min_reliability=None,
        min_rel_volume=None,
    )
    r = resolve_scanner_preset("HIGH_PROBABILITY_ONLY", **{**base, "horizon": HorizonType.SHORT_TERM})
    assert r["min_reliability"] == 0.60 and r["min_rr"] == 1.8
    r2 = resolve_scanner_preset("INTRADAY_MOMENTUM", **{**base, "horizon": HorizonType.SHORT_TERM})
    assert r2["horizon"] == HorizonType.INTRADAY
    # Explicit args always win over the preset.
    r3 = resolve_scanner_preset("BREAKOUT_WATCH", **{**base, "horizon": HorizonType.SHORT_TERM, "min_rr": 3.0})
    assert r3["min_rr"] == 3.0


# ------------------------------------------------------------------ Phase 2 gap fixes


def test_hysteresis_policy_reads_settings() -> None:
    arb = SignalArbiter()
    assert arb.policy.cooldown_seconds == pytest.approx(3600.0)
    assert arb.policy.min_hold_seconds == pytest.approx(1800.0)
    assert arb.policy.flip_confidence_margin == pytest.approx(8.0)


def test_arbiter_state_persists_and_rehydrates(tmp_path) -> None:
    store_path = tmp_path / "arbiter_state.json"

    class _Store:
        def __init__(self):
            self.payload = None

        def read(self):
            return self.payload

        def write(self, p):
            self.payload = p

    shared = _Store()
    a1 = SignalArbiter(state_store=shared)
    sig = SimpleNamespace(
        action=SignalAction.WAIT,
        risk_plan=SimpleNamespace(
            approved=True, entry_price=100.0, stop_loss=95.0, target_1=110.0,
            risk_reward_ratio=2.0, entry_zone=[], strategy_id="S1",
        ),
        strategy_id="S1", strategy_name="S1",
        entry_type="BREAKOUT",
        data_freshness_label="LIVE", is_stale=False, expires_at=None,
        blocking_reasons=[], reasons_pass=[], reasons_block=[], stage_trace=[],
        lifecycle_state=None, lifecycle_history=[],
    )
    a1.arbitrate(
        symbol="AAA", exchange="NSE", horizon="short_term",
        candidate_action=SignalAction.BUY, confidence=80.0,
        regime="SIDEWAYS_MARKET", htf_bias="BULLISH",
        signal=sig, setup={"strategy_name": "S1", "direction": "BULLISH", "confirmed": True},
        technical={"close": 100.0}, ml={"bullish_probability": 0.7}, price=100.0,
        now=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
    )
    assert shared.payload is not None and shared.payload["committed"]

    a2 = SignalArbiter(state_store=shared)
    a2.arbitrate(
        symbol="AAA", exchange="NSE", horizon="short_term",
        candidate_action=SignalAction.SELL, confidence=95.0,
        regime="SIDEWAYS_MARKET", htf_bias="BEARISH",
        signal=sig, setup={"strategy_name": "S1", "direction": "BEARISH", "confirmed": True},
        technical={"close": 100.0}, ml={"bullish_probability": 0.3}, price=100.0,
        now=datetime(2026, 1, 1, 10, 10, tzinfo=timezone.utc),
    )
    # The second process sees the committed BUY and hysteresis refuses the flip.
    assert a2._committed.get(a2.key("AAA", "NSE", "short_term")).action == SignalAction.BUY


# ------------------------------------------------------------------ Phase 6 reporting


def test_walkforward_metrics_include_deflated_sharpe_and_mc_bands() -> None:
    trades = [
        {"return_pct": 1.5, "pnl": 1500.0} if i % 3 else {"return_pct": -0.8, "pnl": -800.0}
        for i in range(40)
    ]
    m = WalkForwardComparisonRunner._metrics_from_returns(trades, bars_evaluated=250)
    assert "deflated_sharpe_ratio" in m
    assert m["deflated_sharpe_ratio"] < m["sharpe_ratio"]  # selection penalty applied
    bands = m["mc_drawdown_bands_pct"]
    assert bands["p5"] <= bands["p50"] <= bands["p95"]


# ------------------------------------------------------------------ Phase 3 leakage suite


def test_shuffle_labels_collapses_model_skill_to_chance() -> None:
    """Leakage canary: destroying the feature->label relationship must collapse AUC.

    If shuffled labels still produce high AUC, features are leaking future information.
    """
    from app.engines.ml.models_tabular import TabularModelSuite

    rng = np.random.default_rng(7)
    n = 220
    X = pd.DataFrame(rng.normal(0, 1, size=(n, 8)), columns=[f"f{i}" for i in range(8)])
    # Real signal: y is a deterministic function of the first two features.
    y_real = pd.Series((X["f0"] + X["f1"] > 0).astype(int), index=X.index)
    y_shuffled = pd.Series(rng.permutation(y_real.to_numpy()), index=X.index)
    X_latest = X.iloc[[-1]]

    suite = TabularModelSuite()
    real = suite.fit_and_evaluate(X, y_real, X_latest, purge_gap=3, embargo_gap=3, fast_mode=True)
    shuffled = suite.fit_and_evaluate(X, y_shuffled, X_latest, purge_gap=3, embargo_gap=3, fast_mode=True)

    real_auc = max(ev.roc_auc for ev in real.values())
    shuf_auc = max(ev.roc_auc for ev in shuffled.values())
    assert real_auc > 0.60, f"real labels should be learnable, got AUC {real_auc}"
    assert shuf_auc < 0.65, f"shuffled labels must collapse to chance, got AUC {shuf_auc}"
