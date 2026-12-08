"""Weighted Multi-Timeframe (MTF) Confirmation Engine across Weekly, Daily, 1h/30m & 15m/5m."""

from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.config import get_settings
from app.engines.price_action.detector import PriceActionEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


class MultiTimeframeEngine:
    """Evaluates role-specific multi-timeframe layers with unified horizon-weighted alignment."""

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
        self.settings = get_settings()

    @classmethod
    def classify_alignment(cls, items: List[Dict[str, Any]], horizon: str = "short_term") -> Dict[str, Any]:
        """Compute canonical weighted MTF score and alignment label from ONE threshold table."""
        settings = get_settings()
        strong_th = float(settings.MTF_STRONG_THRESHOLD)
        moderate_th = float(settings.MTF_MODERATE_THRESHOLD)

        if not items:
            return {
                "mtf_score": 0.0,
                "alignment_quality": "NEUTRAL_CONSOLIDATION",
                "lower_tf_warnings": [],
            }

        weights_map = cls.HORIZON_TF_WEIGHTS.get(horizon, cls.HORIZON_TF_WEIGHTS["short_term"])
        horizon_tfs = set(cls.HORIZON_TIMEFRAMES.get(horizon, ["1d"]))
        weighted_sum = 0.0
        total_weight = 0.0
        scoped_items = [i for i in items if str(i.get("timeframe")) in horizon_tfs] or list(items)
        for item in scoped_items:
            w = float(item.get("weight") or weights_map.get(str(item.get("timeframe")), 0.15))
            if w <= 0:
                continue
            weighted_sum += float(item.get("score", 0.0)) * w
            total_weight += w

        mtf_score = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0
        biases = [str(i.get("bias")) for i in scoped_items if i.get("bias") not in ("NEUTRAL", "SIDEWAYS", "UNCERTAIN", None)]

        if len(biases) >= 2 and len(set(biases)) == 1 and abs(mtf_score) >= strong_th:
            alignment_quality = "STRONG_CONFLUENCE"
        elif abs(mtf_score) >= strong_th and len(set(biases)) <= 1:
            alignment_quality = "STRONG_CONFLUENCE"
        elif len(set(biases)) > 1:
            alignment_quality = "MIXED_TIMEFRAMES"
        elif abs(mtf_score) >= moderate_th:
            alignment_quality = "MODERATE_CONFLUENCE"
        else:
            alignment_quality = "NEUTRAL_CONSOLIDATION"

        lower_tf_warnings: List[str] = []
        ltf_bearish = [str(i["timeframe"]) for i in items if i.get("timeframe") in ("1m", "3m", "5m") and i.get("bias") == "BEARISH"]
        ltf_bullish = [str(i["timeframe"]) for i in items if i.get("timeframe") in ("1m", "3m", "5m") and i.get("bias") == "BULLISH"]
        if mtf_score >= moderate_th and ltf_bearish:
            lower_tf_warnings.append(f"Lower entry timeframes ({', '.join(ltf_bearish)}) currently bearish against higher-TF trend.")
        elif mtf_score <= -moderate_th and ltf_bullish:
            lower_tf_warnings.append(f"Lower entry timeframes ({', '.join(ltf_bullish)}) currently bullish against higher-TF downtrend.")

        return {
            "mtf_score": mtf_score,
            "alignment_quality": alignment_quality,
            "lower_tf_warnings": lower_tf_warnings,
        }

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
        all_items: List[Dict[str, Any]] = []
        weights_map = self.HORIZON_TF_WEIGHTS.get(horizon, self.HORIZON_TF_WEIGHTS["short_term"])
        pre_enr = precomputed_enriched or {}
        pre_sum = precomputed_summaries or {}
        pre_pa = precomputed_pa or {}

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

            all_items.append(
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

        horizon_tfs = set(self.HORIZON_TIMEFRAMES.get(horizon, ["1d"]))
        horizon_items = [i for i in all_items if i["timeframe"] in horizon_tfs] or list(all_items)
        summary_cls = self.classify_alignment(horizon_items, horizon=horizon)
        # Check full 7-TF diagnostics too for any entry-TF divergence warnings
        full_cls = self.classify_alignment(all_items, horizon=horizon)
        warnings = list(dict.fromkeys(summary_cls["lower_tf_warnings"] + full_cls["lower_tf_warnings"]))

        return {
            "items": horizon_items,
            "all_items": all_items,
            "mtf_score": summary_cls["mtf_score"],
            "alignment_quality": summary_cls["alignment_quality"],
            "lower_tf_warnings": warnings,
            "horizon": horizon,
        }
