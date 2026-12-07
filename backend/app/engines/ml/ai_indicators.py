"""Custom AI Indicators derived from ML, Regime, Microstructure & Volatility models."""

from typing import Any, Dict

import numpy as np


def compute_custom_ai_indicators(
    technical: Dict[str, Any],
    smc: Dict[str, Any],
    regime_info: Dict[str, Any],
    bullish_prob: float,
    prob_t1_before_sl: float,
    expected_return_mean: float,
    prediction_reliability: float,
) -> Dict[str, Any]:
    """Compute 13 transparent AI indicators + observable accumulation proxy."""
    rsi = float(technical.get("rsi_14", 50.0))
    adx = float(technical.get("adx_14", 18.0))
    rel_vol = float(technical.get("relative_volume", 1.0))
    cmf = float(technical.get("cmf_20", 0.0))
    rs_nifty = float(technical.get("rs_vs_nifty_roc_10", 0.0))
    squeeze = bool(technical.get("bollinger_squeeze", False))

    garch_vol = float(
        regime_info.get("garch_forecast", {}).get(
            "garch_1d_ann_vol_pct", regime_info.get("volatility_annualized_pct", 15.0)
        )
    )
    regime_score = float(regime_info.get("risk_appetite_score", 50.0))

    # Breakout & Reversal probabilities grounded in calibrated directional prob + structural state
    breakout_prob = float(
        np.clip(
            bullish_prob * 0.55 + (0.20 if squeeze else 0.0) + (0.15 if rel_vol >= 1.3 else 0.0) + (0.10 if adx >= 22 else 0.0),
            0.05,
            0.95,
        )
    )
    reversal_prob = float(
        np.clip(
            (1.0 - bullish_prob if rsi > 68 else bullish_prob if rsi < 32 else 0.35)
            + (0.15 if "SWEEP" in str(smc.get("liquidity_sweep", "")) else 0.0),
            0.05,
            0.95,
        )
    )

    liq_sweep_score = float(np.clip(50.0 + float(smc.get("liquidity_score", 0.0)) * 0.5, 0.0, 100.0))
    smc_setup_score = float(np.clip(50.0 + float(smc.get("smc_score", 0.0)) * 0.5, 0.0, 100.0))
    vol_anomaly_score = float(np.clip((rel_vol - 1.0) * 35.0 + 30.0, 0.0, 100.0))

    trend_exhaustion = float(
        np.clip(
            (max(0.0, rsi - 65.0) * 2.2) + (max(0.0, 35.0 - rsi) * 2.2) + (max(0.0, adx - 40.0) * 1.2),
            0.0,
            100.0,
        )
    )

    rs_ai = float(np.clip(50.0 + rs_nifty * 4.0, 0.0, 100.0))
    trade_quality = float(
        np.clip(
            0.35 * (prob_t1_before_sl * 100.0)
            + 0.30 * prediction_reliability
            + 0.20 * smc_setup_score
            + 0.15 * regime_score,
            0.0,
            100.0,
        )
    )

    # Observable accumulation proxy (never claimed as confirmed institutional activity)
    accum_proxy_score = float(np.clip(50.0 + cmf * 100.0 + (rel_vol - 1.0) * 15.0, 0.0, 100.0))

    return {
        "ml_trend_probability": round(bullish_prob, 4),
        "breakout_probability": round(breakout_prob, 4),
        "reversal_probability": round(reversal_prob, 4),
        "liquidity_sweep_score": round(liq_sweep_score, 2),
        "smart_money_setup_score": round(smc_setup_score, 2),
        "volume_anomaly_score": round(vol_anomaly_score, 2),
        "volatility_forecast_ann_pct": round(garch_vol, 2),
        "market_regime_score": round(regime_score, 2),
        "relative_strength_ai": round(rs_ai, 2),
        "trend_exhaustion_score": round(trend_exhaustion, 2),
        "expected_return_predictor_pct": round(expected_return_mean, 3),
        "trade_quality_score": round(trade_quality, 2),
        "prediction_reliability_score": round(prediction_reliability, 2),
        "institutional_accumulation_proxy": {
            "score": round(accum_proxy_score, 2),
            "disclaimer": "Proxy derived from observable CMF, OBV & relative volume evidence; not confirmed institutional order flow.",
        },
    }
