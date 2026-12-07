"""Weighted Multi-Timeframe (MTF) Confirmation Engine across Weekly, Daily, 1h/30m & 15m/5m."""

from typing import Any, Dict, List, Optional

import pandas as pd

from app.engines.price_action.detector import PriceActionEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


class MultiTimeframeEngine:
    """Evaluates role-specific multi-timeframe layers with horizon-weighted alignment."""

    HORIZON_TIMEFRAMES: Dict[str, List[str]] = {
        "scalping": ["1m", "3m", "5m", "15m", "1h"],
        "intraday": ["5m", "15m", "30m", "1h", "1d"],
        "short_term": ["15m", "1h", "1d", "1wk"],
        "swing": ["1h", "1d", "1wk"],
    }

    HORIZON_TF_WEIGHTS: Dict[str, Dict[str, float]] = {
        "scalping": {"1m": 0.25, "3m": 0.25, "5m": 0.25, "15m": 0.15, "1h": 0.10},
        "intraday": {"5m": 0.20, "15m": 0.30, "30m": 0.20, "1h": 0.15, "1d": 0.15},
        "short_term": {"15m": 0.10, "1h": 0.25, "1d": 0.45, "1wk": 0.20},
        "swing": {"1h": 0.10, "1d": 0.45, "1wk": 0.45},
    }

    TIMEFRAME_ROLES: Dict[str, str] = {
        "1wk": "OVERALL_STRUCTURE_MAJOR_SR",
        "1d": "TRADING_DIRECTION_SMC_VOLUME",
        "1h": "SETUP_CONFIRMATION_ENTRY_STRUCTURE",
        "30m": "SETUP_CONFIRMATION_ENTRY_STRUCTURE",
        "15m": "ENTRY_TIMING_MOMENTUM_LIQUIDITY",
        "5m": "ENTRY_TIMING_MOMENTUM_LIQUIDITY",
        "3m": "ENTRY_TIMING_MOMENTUM_LIQUIDITY",
        "1m": "ENTRY_TIMING_MOMENTUM_LIQUIDITY",
    }

    def __init__(self, technical_engine: TechnicalAnalysisEngine | None = None) -> None:
        self.technical_engine = technical_engine or TechnicalAnalysisEngine()
        self.pa_engine = PriceActionEngine()

    def evaluate(
        self,
        timeframe_dfs: Dict[str, pd.DataFrame],
        horizon: str = "short_term",
        precomputed_enriched: Optional[Dict[str, pd.DataFrame]] = None,
        precomputed_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
        precomputed_pa: Optional[Dict[str, Dict[str, Any]]] = None,
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Score each timeframe according to its analytical role and compute weighted MTF score."""
        items: List[Dict[str, Any]] = []
        weights_map = self.HORIZON_TF_WEIGHTS.get(horizon, self.HORIZON_TF_WEIGHTS["short_term"])
        pre_enr = precomputed_enriched or {}
        pre_sum = precomputed_summaries or {}
        pre_pa = precomputed_pa or {}

        weighted_sum = 0.0
        total_weight = 0.0

        for tf, df in timeframe_dfs.items():
            if df is None or len(df) < 20:
                continue
            enriched = pre_enr[tf] if tf in pre_enr else self.technical_engine.compute_dataframe(df, benchmark_df=benchmark_df)
            summary = pre_sum[tf] if tf in pre_sum else self.technical_engine.summarize(enriched)
            pa = pre_pa[tf] if tf in pre_pa else self.pa_engine.analyze(enriched)

            t_score = float(summary["technical_score"])
            pa_score = float(pa.get("price_action_score", 0.0))
            layer_score = round(0.65 * t_score + 0.35 * pa_score, 2)
            bias = "BULLISH" if layer_score >= 15 else ("BEARISH" if layer_score <= -15 else "NEUTRAL")
            above_ema_21 = summary["close"] > summary["ema_21"]

            rel_vol = float(summary.get("relative_volume", 1.0))
            vol_state = "EXPANSION" if rel_vol >= 1.35 else ("LOW" if rel_vol < 0.7 else "NORMAL")
            weight = float(weights_map.get(tf, 0.15))

            items.append(
                {
                    "timeframe": tf,
                    "role": self.TIMEFRAME_ROLES.get(tf, "SUPPORTING_LAYER"),
                    "bias": bias,
                    "structure": pa.get("market_structure", "UNKNOWN"),
                    "nearest_support": pa.get("nearest_support"),
                    "nearest_resistance": pa.get("nearest_resistance"),
                    "rsi_14": summary["rsi_14"],
                    "adx_14": summary["adx_14"],
                    "volume_state": vol_state,
                    "above_ema_21": above_ema_21,
                    "weight": round(weight, 2),
                    "score": layer_score,
                }
            )
            weighted_sum += layer_score * weight
            total_weight += weight

        mtf_score = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0

        biases = [i["bias"] for i in items if i["bias"] != "NEUTRAL"]
        if len(biases) >= 2 and len(set(biases)) == 1:
            alignment_quality = "STRONG_CONFLUENCE"
        elif abs(mtf_score) >= 20.0:
            alignment_quality = "MODERATE_CONFLUENCE"
        elif len(set(biases)) > 1:
            alignment_quality = "MIXED_TIMEFRAMES"
        else:
            alignment_quality = "NEUTRAL_CONSOLIDATION"

        return {
            "items": items,
            "mtf_score": mtf_score,
            "alignment_quality": alignment_quality,
            "horizon": horizon,
        }
