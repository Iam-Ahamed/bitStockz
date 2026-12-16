"""Tests for monotonic quantile regression, per-regime calibration, and uncertainty penalties."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.ml.model_manager import ModelManager
from app.engines.ml.models_tabular import apply_regime_calibrator, fit_regime_calibrators
from app.engines.ml.pooled_trainer import PooledCrossSectionalTrainer
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.risk.manager import RiskManagementEngine
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType, SignalAction


def _make_df(n: int = 140, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-15", periods=n, tz="Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    rets = rng.normal(0.001, 0.015, size=n)
    close = 500.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = close[0] * 0.995
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.015, size=n))
    vol = rng.integers(300_000, 2_000_000, size=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_monotonic_quantiles_and_regime_calibration_e2e(tmp_path):
    mm = ModelManager(artifacts_root=tmp_path)
    df_by_sym = {f"SYM{i}": _make_df(140, seed=30 + i) for i in range(6)}
    secs = {f"SYM{i}": "IT" for i in range(6)}

    trainer = PooledCrossSectionalTrainer(model_manager=mm)
    res = trainer.train_and_promote(
        horizon="short_term",
        n_splits=2,
        force_promote=True,
        df_by_symbol=df_by_sym,
        sector_by_symbol=secs,
    )
    assert res["promoted"] is True

    enr = TechnicalAnalysisEngine().compute_dataframe(df_by_sym["SYM0"])
    pred = MLPredictionEngine(model_manager=mm).predict_next(
        enr,
        horizon="short_term",
        symbol="SYM0",
        use_saved_model=True,
        fast_screener_mode=True,
    )
    p10 = pred["expected_return_p10"]
    p50 = pred["expected_return_p50"]
    p90 = pred["expected_return_p90"]
    width = pred["uncertainty_width"]
    assert p10 is not None and p50 is not None and p90 is not None
    assert p10 <= p50 <= p90
    assert np.isclose(width, round(p90 - p10, 3), atol=1e-3)
    assert width >= 0.0
    assert pred["calibration_regime_bucket"] is not None


def test_per_regime_calibration_reliability():
    rng = np.random.default_rng(77)
    n = 600
    oof_probs = np.clip(rng.uniform(0.15, 0.85, size=n), 0.01, 0.99)
    regimes = np.array(["STRONG_BULLISH_TREND"] * 200 + ["STRONG_BEARISH_TREND"] * 200 + ["HIGH_VOLATILITY_MARKET"] * 200)
    # Different true hit rates per regime
    true_p = np.where(
        regimes == "STRONG_BULLISH_TREND",
        np.clip(oof_probs * 0.8 + 0.15, 0.05, 0.95),
        np.where(regimes == "STRONG_BEARISH_TREND", np.clip(oof_probs * 0.5 + 0.05, 0.05, 0.95), np.clip(oof_probs * 0.6 + 0.10, 0.05, 0.95)),
    )
    y_true = (rng.uniform(0.0, 1.0, size=n) < true_p).astype(int)
    oof_mask = np.ones(n, dtype=bool)

    cals = fit_regime_calibrators(oof_probs, y_true, oof_mask, regimes)
    assert {"BULL", "BEAR", "HIGH_VOL"}.issubset(set(cals.keys()))
    for bucket, info in cals.items():
        assert info["brier_after"] <= info["brier_before"] + 0.01
        assert info["ece"] < 0.15

    cal_bull, scope_b, _ = apply_regime_calibrator(0.65, "STRONG_BULLISH_TREND", cals)
    cal_bear, scope_r, _ = apply_regime_calibrator(0.65, "STRONG_BEARISH_TREND", cals)
    assert scope_b == "BULL" and scope_r == "BEAR"
    assert cal_bull > cal_bear


def test_ranking_and_risk_penalize_wide_uncertainty():
    base_ml = {
        "production_ready": True,
        "validation_roc_auc": 0.56,
        "bullish_probability": 0.65,
        "prediction_uncertainty": 0.25,
        "expected_return_p10": 0.2,
        "expected_return_p50": 2.5,
        "expected_return_p90": 4.2,
        "uncertainty_width": 4.0,
    }
    wide_ml = {
        **base_ml,
        "expected_return_p10": -6.5,
        "expected_return_p50": 1.2,
        "expected_return_p90": 7.5,
        "uncertainty_width": 14.0,
    }
    common_args = dict(
        action=SignalAction.BUY,
        regime="WEAK_BULLISH_TREND",
        technical={"rs_vs_nifty_roc_10": 1.5, "relative_volume": 1.4, "atr_pct": 1.8},
        price_action={"price_action_score": 45.0},
        smc={"smc_score": 40.0},
        mtf={"mtf_score": 45.0},
        selected_strategy=None,
        expected_return_pct=2.5,
        risk_reward_ratio=2.0,
        avg_daily_turnover_cr=50.0,
        risk_approved=True,
    )
    r_tight = RiskAdjustedRankingEngine.score(ml=base_ml, **common_args)
    r_wide = RiskAdjustedRankingEngine.score(ml=wide_ml, **common_args)
    assert r_wide.score_breakdown["quantile_uncertainty_penalty"] < 0.0
    assert r_wide.ranking_score < r_tight.ranking_score

    rm = RiskManagementEngine()
    p_tight = rm.build_risk_plan(
        action=SignalAction.BUY, entry_price=500.0, atr_14=8.0, horizon=HorizonType.SHORT_TERM, ml_prediction=base_ml
    )
    p_wide = rm.build_risk_plan(
        action=SignalAction.BUY, entry_price=500.0, atr_14=8.0, horizon=HorizonType.SHORT_TERM, ml_prediction=wide_ml
    )
    assert p_wide.position_size_multiplier < p_tight.position_size_multiplier
    assert any("Wide ML return uncertainty" in w for w in p_wide.risk_warnings)
