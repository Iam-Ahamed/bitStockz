"""Phase 3 Meta-Labeling Tests: candidate-only training, aligned barriers, sample uniqueness, veto."""

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.engines.ml.meta_labeling import (
    BEARISH,
    BULLISH,
    build_candidate_series,
    build_meta_label_dataset,
    horizon_barrier_geometry,
    sample_uniqueness_weights,
)
from app.engines.ml.models_meta import MetaLabelModelSuite, expectancy_by_bucket, precision_at_k
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.combinations import EmaVwapRsiStrategy
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_ohlcv(bars: int = 300, seed: int = 4242) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=bars, freq="B", tz="UTC")
    rets = rng.normal(loc=0.0006, scale=0.012, size=bars)
    closes = 1000.0 * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.002, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=bars)))
    vols = rng.integers(800_000, 3_000_000, size=bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def _ctx(df: pd.DataFrame) -> StrategyContext:
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    return StrategyContext(
        symbol="TEST",
        timeframe="1d",
        enriched_df=enriched,
        technical=TechnicalAnalysisEngine().summarize(enriched),
        price_action={},
        smc={},
        ict={},
    )


# --------------------------------------------------------------- barrier geometry


def test_barrier_geometry_matches_the_live_risk_plan() -> None:
    """The meta-label barrier must use the SAME ATR stop multiple as the risk engine."""
    from app.engines.risk.manager import RiskManagementEngine

    settings = get_settings()
    for horizon in ("scalping", "intraday", "short_term", "swing"):
        geo = horizon_barrier_geometry(horizon)
        live_mult = RiskManagementEngine.HORIZON_ATR_STOP_MULT[horizon]
        assert geo.stop_mult == max(live_mult, settings.MIN_STOP_ATR_MULT)
        assert geo.min_rr == settings.MIN_RISK_REWARD_RATIO
        assert geo.holding_bars >= 1


def test_meta_label_labels_use_the_target_before_stop_triple_barrier() -> None:
    """A candidate whose target is touched first is labelled 1; stop-first is labelled 0."""
    df = _make_ohlcv(60, seed=11)
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    geo = horizon_barrier_geometry("short_term")

    # Force a clean bullish candidate on bar 5 with a deterministic target hit.
    df2 = df.copy()
    df2.loc[df2.index[6], "high"] = df2.loc[df2.index[5], "close"] * 1.10
    df2.loc[df2.index[6], "low"] = df2.loc[df2.index[5], "close"] * 1.001
    enriched = TechnicalAnalysisEngine().compute_dataframe(df2)

    cand = pd.Series(0, index=enriched.index, dtype=int)
    cand.iloc[5] = BULLISH
    X = pd.DataFrame({"f": np.arange(len(enriched), dtype=float)}, index=enriched.index)

    ds = build_meta_label_dataset(enriched, X, cand, geo)
    assert ds.n_candidates == 1
    assert ds.y_meta.iloc[5] == 1.0
    # A non-candidate bar carries no label at all.
    assert np.isnan(ds.y_meta.iloc[10])


def test_meta_label_stop_hit_is_labelled_zero() -> None:
    df = _make_ohlcv(60, seed=12)
    df2 = df.copy()
    df2.loc[df2.index[6], "low"] = df2.loc[df2.index[5], "close"] * 0.85
    df2.loc[df2.index[6], "high"] = df2.loc[df2.index[5], "close"] * 1.001
    enriched = TechnicalAnalysisEngine().compute_dataframe(df2)
    geo = horizon_barrier_geometry("short_term")
    cand = pd.Series(0, index=enriched.index, dtype=int)
    cand.iloc[5] = BULLISH
    X = pd.DataFrame({"f": np.arange(len(enriched), dtype=float)}, index=enriched.index)
    ds = build_meta_label_dataset(enriched, X, cand, geo)
    assert ds.y_meta.iloc[5] == 0.0


def test_short_candidates_are_labelled_with_inverted_barriers() -> None:
    df = _make_ohlcv(60, seed=13)
    df2 = df.copy()
    df2.loc[df2.index[6], "low"] = df2.loc[df2.index[5], "close"] * 0.90
    df2.loc[df2.index[6], "high"] = df2.loc[df2.index[5], "close"] * 0.999
    enriched = TechnicalAnalysisEngine().compute_dataframe(df2)
    geo = horizon_barrier_geometry("short_term")
    cand = pd.Series(0, index=enriched.index, dtype=int)
    cand.iloc[5] = BEARISH
    X = pd.DataFrame({"f": np.arange(len(enriched), dtype=float)}, index=enriched.index)
    ds = build_meta_label_dataset(enriched, X, cand, geo)
    assert ds.y_meta.iloc[5] == 1.0
    assert ds.n_short == 1


# --------------------------------------------------------------- sample uniqueness


def test_sample_uniqueness_weights_discount_overlapping_events() -> None:
    """Overlapping barrier windows must be down-weighted; isolated events keep weight 1."""
    isolated = sample_uniqueness_weights([0], [5])
    assert isolated.tolist() == [1.0]

    # Two events whose barrier windows overlap -> each is discounted below 1.
    overlapping = sample_uniqueness_weights([0, 3], [5, 6])
    assert all(w < 1.0 for w in overlapping)

    # Non-overlapping events keep full weight.
    disjoint = sample_uniqueness_weights([0, 6], [5, 11])
    assert all(w == pytest.approx(1.0) for w in disjoint)


def test_meta_label_dataset_assigns_weights_only_to_candidates() -> None:
    df = _make_ohlcv(80, seed=14)
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    geo = horizon_barrier_geometry("short_term")
    cand = pd.Series(0, index=enriched.index, dtype=int)
    cand.iloc[10] = BULLISH
    cand.iloc[12] = BEARISH
    cand.iloc[40] = BULLISH
    X = pd.DataFrame({"f": np.arange(len(enriched), dtype=float)}, index=enriched.index)
    ds = build_meta_label_dataset(enriched, X, cand, geo)
    assert ds.n_candidates == 3
    assert (ds.weights[ds.candidates == 0] == 0.0).all()
    assert (ds.weights[ds.candidates != 0] > 0.0).all()


# --------------------------------------------------------------- candidate series


def test_candidate_series_is_a_majority_vote_and_drops_ties() -> None:
    df = _make_ohlcv(120, seed=15)
    ctx = _ctx(df)

    class _Bull:
        strategy_name = "BULL"

        def signal_series(self, c):
            return pd.Series(1, index=c.enriched_df.index)

    class _Bear:
        strategy_name = "BEAR"

        def signal_series(self, c):
            return pd.Series(-1, index=c.enriched_df.index)

    series = build_candidate_series([_Bull(), _Bear()], ctx)
    # A perfect tie on every bar means no candidate at all.
    assert (series == 0).all()

    series_bull = build_candidate_series([_Bull(), _Bull()], ctx)
    assert (series_bull == 1).all()


def test_registry_candidate_series_uses_the_real_strategy_layer() -> None:
    from app.engines.strategies.registry import StrategyRegistry

    df = _make_ohlcv(160, seed=16)
    ctx = _ctx(df)
    reg = StrategyRegistry()
    series = reg.candidate_series(ctx, horizon="short_term")
    assert len(series) == len(ctx.enriched_df)
    assert set(series.unique()).issubset({-1, 0, 1})
    # The EMA strategy alone must produce at least some directional candidates.
    ema_only = build_candidate_series([EmaVwapRsiStrategy()], ctx)
    assert (ema_only != 0).sum() > 0


# --------------------------------------------------------------- metrics helpers


def test_precision_at_k_selects_the_highest_probability_samples() -> None:
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3])
    assert precision_at_k(y, p, k=2) == pytest.approx(1.0)
    assert precision_at_k(y, p, k=5) == pytest.approx(0.4)


def test_expectancy_by_bucket_is_monotone_in_probability() -> None:
    y = np.concatenate([np.ones(50), np.zeros(50)])
    p = np.concatenate([np.full(50, 0.8), np.full(50, 0.2)])
    rows = expectancy_by_bucket(y, p, reward=1.5, risk=1.0, cost=0.05, n_buckets=5)
    assert rows
    evs = [r["ev_per_unit_risk"] for r in rows]
    assert evs[0] < evs[-1]


# --------------------------------------------------------------- model suite


def test_meta_label_suite_trains_only_on_candidates_and_reports_oos_metrics() -> None:
    """The meta-labeler must fit on candidate bars only and report OOS calibration metrics."""
    rng = np.random.default_rng(99)
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="B", tz="UTC")
    signal = rng.normal(size=n)
    # Probability of hitting the target rises with the first feature.
    prob = 1.0 / (1.0 + np.exp(-(1.6 * signal - 0.6)))
    y = (rng.random(n) < prob).astype(int)
    X = pd.DataFrame({"signal": signal, "noise": rng.normal(size=n)}, index=idx)
    w = pd.Series(1.0, index=idx)
    X_latest = X.iloc[[-1]]

    suite = MetaLabelModelSuite()
    evals = suite.fit_and_evaluate(X, pd.Series(y, index=idx), w, X_latest, side="long", purge_gap=3, embargo_gap=3)
    assert evals
    ref = evals["xgboost"]
    assert ref.n_candidates == n
    assert ref.n_oof > 0
    assert 0.0 <= ref.roc_auc <= 1.0
    assert 0.0 <= ref.brier_score <= 1.0
    assert ref.reliability_curve is not None
    assert ref.bucket_expectancy is not None


def test_meta_label_suite_refuses_degenerate_training_sets() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="B", tz="UTC")
    X = pd.DataFrame({"a": np.arange(10, dtype=float)}, index=idx)
    y = pd.Series(np.zeros(10, dtype=int), index=idx)
    w = pd.Series(1.0, index=idx)
    suite = MetaLabelModelSuite()
    evals = suite.fit_and_evaluate(X, y, w, X.iloc[[-1]], side="long")
    # Degenerate labels still return an evaluation object but never claim a real AUC.
    for ev in evals.values():
        assert ev.roc_auc == pytest.approx(0.5)


# --------------------------------------------------------------- decision integration


def _generator_inputs(**overrides) -> dict:
    base = {
        "technical": {
            "close": 1000.0,
            "ema_9": 990.0,
            "ema_20": 980.0,
            "ema_50": 950.0,
            "vwap": 992.0,
            "atr_14": 20.0,
            "atr_pct": 2.0,
            "rsi_14": 58.0,
            "adx_14": 28.0,
            "relative_volume": 1.3,
            "ema_50_slope_pct": 1.2,
            "dist_ema20_atr": 1.0,
            "beta_vs_nifty": 1.0,
            "beta_adjusted_alpha_10_pct": 1.5,
            "rs_vs_nifty_roc_10": 3.0,
            "technical_score": 82.0,
        },
        "price_action": {
            "market_structure": "UPTREND_HH_HL",
            "price_action_score": 72.0,
            "nearest_support": 965.0,
            "nearest_resistance": 1200.0,
            "supply_zones": [],
            "demand_zones": [],
            "breakouts": [],
            "structure_events": [{"type": "BOS", "direction": "BULLISH"}],
        },
        "smc": {
            "smc_score": 60.0,
            "choch_detected": "NONE",
            "bos_events": ["BULLISH_BOS"],
            "liquidity_sweep": "NONE",
            "fvgs": [],
        },
        "ict": {
            "ict_score": 40.0,
            "zone": "DISCOUNT",
            "dealing_range_low": 950.0,
            "dealing_range_high": 1100.0,
            "dealing_position_pct": 33.3,
            "ist_killzone": "NSE_MORNING_KILLZONE",
        },
        "mtf": {
            "mtf_score": 70.0,
            "alignment_quality": "STRONG_CONFLUENCE",
            "items": [{"timeframe": "1d", "rsi_14": 58.0, "nearest_resistance": 1200.0}],
        },
        "ml": {
            "production_ready": True,
            "bullish_probability": 0.70,
            "bearish_probability": 0.30,
            "validation_roc_auc": 0.62,
            "ml_score": 40.0,
            "per_model_metrics": {"xgboost": {"prob_calibrated": 0.70, "is_calibrated": True}},
        },
        "best_setup": {
            "strategy_name": "TEST_STRAT",
            "direction": "BULLISH",
            "confirmed": True,
            "entry_price": 1000.0,
            "stop_loss_reference": 965.0,
            "target_reference": 1100.0,
            "target_2_reference": 1150.0,
            "invalidating_condition": "Close below EMA20",
        },
    }
    base.update(overrides)
    return base


def test_meta_label_veto_blocks_a_buy_whose_probability_is_too_low() -> None:
    from app.engines.signals.generator import SignalGenerationEngine
    from app.schemas.signal import HorizonType, SignalAction

    data = _generator_inputs()
    data["ml"]["meta_label"] = {
        "status": "validated",
        "bullish_probability": 0.31,
        "bearish_probability": 0.64,
        "reason": "Meta-labeler validated on candidate bars.",
    }

    sig = SignalGenerationEngine().generate(
        symbol="TEST",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        ml=data["ml"],
        best_setup=data["best_setup"],
    )
    assert sig.action == SignalAction.WAIT
    assert any("Meta-label veto" in r for r in sig.blocking_reasons)


def test_meta_label_gate_is_skipped_when_the_meta_labeler_is_not_validated() -> None:
    """A thin candidate set must never silently veto every signal."""
    from app.engines.signals.generator import SignalGenerationEngine
    from app.schemas.signal import HorizonType

    data = _generator_inputs()
    data["ml"]["meta_label"] = {
        "status": "insufficient_candidates",
        "bullish_probability": 0.10,
        "bearish_probability": 0.10,
        "reason": "Not enough candidates.",
    }

    sig = SignalGenerationEngine().generate(
        symbol="TEST",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="STRONG_BULLISH_TREND",
        technical=data["technical"],
        price_action=data["price_action"],
        smc=data["smc"],
        ict=data["ict"],
        mtf=data["mtf"],
        ml=data["ml"],
        best_setup=data["best_setup"],
    )
    assert not any("Meta-label veto" in r for r in sig.blocking_reasons)


def test_arbitration_chain_records_the_meta_label_stage() -> None:
    """The chain must expose the meta-label decision as an explicit stage."""
    from app.engines.arbitration import STAGE_ORDER, ArbitrationChain, ArbitrationContext
    from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut

    assert "META_LABEL" in STAGE_ORDER

    plan = RiskPlanOut(
        approved=True,
        entry_price=1000.0,
        stop_loss=965.0,
        target_1=1100.0,
        risk_reward_ratio=2.0,
        strategy_id="STRAT_A",
    )
    signal = SignalOut(
        symbol="TEST",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        strategy_id="STRAT_A",
        strategy_name="STRAT_A",
        entry_type="BREAKOUT",
        confidence_score=80.0,
        composite_score=60.0,
        regime="STRONG_BULLISH_TREND",
        risk_plan=plan,
        rationale=[],
        component_scores={},
        shap_drivers={},
        generated_at=pd.Timestamp("2026-01-01", tz="UTC"),
    )
    ctx = ArbitrationContext(
        symbol="TEST",
        horizon="short_term",
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        candidate_action=SignalAction.BUY,
        signal=signal,
        setup={"strategy_name": "STRAT_A", "direction": "BULLISH", "confirmed": True},
        technical={"close": 1000.0},
        ml={"production_ready": True, "bullish_probability": 0.70, "meta_label": {"status": "validated", "bullish_probability": 0.31}},
    )
    res = ArbitrationChain().evaluate(ctx)
    assert res.action == SignalAction.WAIT
    assert res.blocked_at == "META_LABEL"
    assert any("Meta-label" in r for r in res.reasons_block)
