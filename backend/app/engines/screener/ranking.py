"""Risk-Adjusted Stock Ranking Engine (non-probability composite score + Signal Quality Level)."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np

from app.core.config import get_settings
from app.engines.strategies.base import StrategySetup
from app.schemas.signal import SignalAction


class SignalQualityLevel(str, Enum):
    HIGH_QUALITY = "High-quality setup"
    MODERATE_QUALITY = "Moderate-quality setup"
    WATCHLIST_CANDIDATE = "Watchlist candidate"
    INSUFFICIENT_CONFIRMATION = "Insufficient confirmation"
    AVOID_HIGH_RISK = "Avoid / high risk"


@dataclass
class RankingAssessment:
    ranking_score: float  # 0-100 risk-adjusted rank (explicitly NOT a calibrated probability)
    quality_level: str
    score_breakdown: Dict[str, float]
    expected_value_pct: Optional[float] = None  # EV = p*reward - (1-p)*risk - costs, in % of entry


class RiskAdjustedRankingEngine:
    """Computes a multi-factor risk-adjusted score separated from calibrated ML probability."""

    @staticmethod
    def score(
        action: SignalAction,
        regime: str,
        technical: Dict[str, Any],
        price_action: Dict[str, Any],
        smc: Dict[str, Any],
        mtf: Dict[str, Any],
        ml: Dict[str, Any],
        selected_strategy: Optional[StrategySetup],
        expected_return_pct: Optional[float],
        risk_reward_ratio: Optional[float],
        avg_daily_turnover_cr: float,
        sector_momentum_pct: float = 0.0,
        risk_approved: Optional[bool] = None,
        suppress_stock_rs: bool = False,
        feedback_multiplier: float = 1.0,
    ) -> RankingAssessment:
        # 1. ML Probability Quality (zero effect when production_ready=False)
        ml_active = ml.get("production_ready") is not False
        prod_ready = bool(ml.get("production_ready", False))
        oof_auc = float(ml.get("validation_roc_auc") or 0.5)
        bull_prob = ml.get("bullish_probability") if ml_active else None
        ml_quality = 0.0
        if bull_prob is not None:
            edge = abs(float(bull_prob) - 0.5) * 2.0  # 0..1
            auc_factor = max(0.2, min(1.5, (oof_auc - 0.45) * 8.0))
            ml_quality = edge * 14.0 * auc_factor * (1.15 if prod_ready else 0.70)

        # 2. Expected Return & Risk/Reward
        exp_ret_pts = min(10.0, max(0.0, float(expected_return_pct or 0.0) * 2.5))
        rr_pts = min(12.0, max(0.0, (float(risk_reward_ratio or 0.0) - 1.0) * 8.0))

        # 3. MTF Weighted Alignment
        mtf_pts = min(12.0, abs(float(mtf.get("mtf_score", 0.0))) * 0.16)

        # 4. Market Regime Fit
        if regime in ("STRONG_BULLISH_TREND", "STRONG_BEARISH_TREND"):
            regime_pts = 9.0
        elif regime in ("WEAK_BULLISH_TREND", "WEAK_BEARISH_TREND", "LOW_VOLATILITY_MARKET"):
            regime_pts = 6.5
        elif regime == "SIDEWAYS_MARKET":
            regime_pts = 4.5
        else:
            regime_pts = 1.5  # HIGH_VOLATILITY / UNUSUAL

        # 5. Sector Strength & Relative Strength vs NIFTY (suppressed if beta-explained in >75% breadth rally)
        rs_nifty = float(technical.get("rs_vs_nifty_roc_10", 0.0))
        if action == SignalAction.SELL:
            sector_pts = min(6.0, max(0.0, -sector_momentum_pct * 2.0 + 2.0))
            rs_pts = 0.0 if suppress_stock_rs else min(8.0, max(0.0, -rs_nifty * 2.0 + 2.0))
        else:
            sector_pts = min(6.0, max(0.0, sector_momentum_pct * 2.0 + 2.0))
            rs_pts = 0.0 if suppress_stock_rs else min(8.0, max(0.0, rs_nifty * 2.0 + 2.0))

        # 6. Volume Confirmation
        rel_vol = float(technical.get("relative_volume", 1.0))
        vol_pts = min(8.0, max(0.0, (rel_vol - 0.7) * 6.0))

        # 7. Price Action & SMC Setup Quality
        pa_pts = min(9.0, abs(float(price_action.get("price_action_score", 0.0))) * 0.12)
        smc_pts = min(9.0, abs(float(smc.get("smc_score", 0.0))) * 0.12)

        # 8. Liquidity
        liq_pts = min(6.0, np.log1p(max(avg_daily_turnover_cr, 0.0)) * 1.5)

        # 9. Strategy Out-of-Sample Performance
        oos_pts = 0.0
        if selected_strategy and selected_strategy.historical_performance:
            hp = selected_strategy.historical_performance
            trades = int(hp.get("trades", 0))
            wr = float(hp.get("win_rate_pct", 0.0))
            pf = float(hp.get("profit_factor", 0.0))
            if trades >= 3:
                oos_pts = min(10.0, max(0.0, (wr - 40.0) * 0.25 + max(0.0, (pf - 1.0) * 4.0)))

        # 10. Prediction Uncertainty & Quantile Interval Penalty (zero effect when production_ready=False)
        if ml_active:
            uncertainty = float(ml.get("prediction_uncertainty") if ml.get("prediction_uncertainty") is not None else 0.5)
            uncertainty_penalty = uncertainty * 15.0
            q_p10 = ml.get("expected_return_p10")
            q_p50 = ml.get("expected_return_p50")
            q_width = ml.get("uncertainty_width")
            quantile_penalty = 0.0
            if q_width is not None:
                quantile_penalty += max(0.0, (float(q_width) - 4.0) * 1.1)
            if q_p10 is not None and q_p50 is not None:
                downside_excess = max(0.0, -float(q_p10) - max(0.0, float(q_p50)))
                quantile_penalty += downside_excess * 1.2
            quantile_penalty = round(float(min(14.0, quantile_penalty)), 2)
        else:
            uncertainty_penalty = 0.0
            quantile_penalty = 0.0

        # 11. Expected Value (Phase 5): zero effect when production_ready=False.
        expected_value_pct: Optional[float] = None
        side_prob: Optional[float] = None
        meta = (ml.get("meta_label") or {}) if ml_active else {}
        if ml_active and str(meta.get("status") or "") == "validated":
            side_prob = (
                meta.get("bullish_probability")
                if action == SignalAction.BUY
                else meta.get("bearish_probability")
            )
            side_prob = float(side_prob) if side_prob is not None else None
        if ml_active and side_prob is None:
            t1_prob = ml.get("prob_target1_before_sl")
            bull_p = ml.get("bullish_probability")
            base_p = t1_prob if t1_prob is not None else bull_p
            if base_p is not None:
                base_p = float(base_p)
                side_prob = base_p if action == SignalAction.BUY else (1.0 - base_p)
        if side_prob is not None and action != SignalAction.WAIT:
            reward_pct = float(expected_return_pct or 0.0)
            rr = float(risk_reward_ratio or 0.0)
            risk_pct = (reward_pct / rr) if rr > 0 else reward_pct
            cost_pct = float(get_settings().EV_ROUNDTRIP_COST_PCT)
            expected_value_pct = round(
                side_prob * reward_pct - (1.0 - side_prob) * risk_pct - cost_pct, 4
            )
            ev_pts = float(np.clip(expected_value_pct * 6.0, -12.0, 14.0))
        else:
            ev_pts = 0.0

        total = (
            ml_quality
            + exp_ret_pts
            + rr_pts
            + mtf_pts
            + regime_pts
            + sector_pts
            + rs_pts
            + vol_pts
            + pa_pts
            + smc_pts
            + liq_pts
            + oos_pts
            + ev_pts
            - uncertainty_penalty
            - quantile_penalty
        )
        fb_mult = float(np.clip(feedback_multiplier, 0.55, 1.15))
        feedback_adj = total * (fb_mult - 1.0)
        ranking_score = round(float(np.clip(total * fb_mult, 0.0, 100.0)), 2)

        # Assign explicit Signal Quality Level consistent with Risk Gate approval
        atr_pct = float(technical.get("atr_pct", 1.5))
        if risk_approved is False or action == SignalAction.WAIT:
            if regime == "UNUSUAL_MARKET_CONDITIONS" or atr_pct >= 5.0:
                quality_level = SignalQualityLevel.AVOID_HIGH_RISK.value
            elif ranking_score >= 42.0:
                quality_level = SignalQualityLevel.WATCHLIST_CANDIDATE.value
            else:
                quality_level = SignalQualityLevel.INSUFFICIENT_CONFIRMATION.value
        elif regime == "UNUSUAL_MARKET_CONDITIONS" or atr_pct >= 5.0:
            quality_level = SignalQualityLevel.MODERATE_QUALITY.value
        elif ranking_score >= 68.0 and (risk_reward_ratio or 0.0) >= 1.7:
            quality_level = SignalQualityLevel.HIGH_QUALITY.value
        elif ranking_score >= 52.0:
            quality_level = SignalQualityLevel.MODERATE_QUALITY.value
        elif ranking_score >= 42.0:
            quality_level = SignalQualityLevel.WATCHLIST_CANDIDATE.value
        else:
            quality_level = SignalQualityLevel.INSUFFICIENT_CONFIRMATION.value

        breakdown = {
            "ml_quality": round(ml_quality, 2),
            "expected_return": round(exp_ret_pts, 2),
            "risk_reward": round(rr_pts, 2),
            "mtf_alignment": round(mtf_pts, 2),
            "regime": round(regime_pts, 2),
            "sector_rs": round(sector_pts + rs_pts, 2),
            "volume": round(vol_pts, 2),
            "pa_smc": round(pa_pts + smc_pts, 2),
            "liquidity": round(liq_pts, 2),
            "strategy_oos": round(oos_pts, 2),
            "expected_value": round(ev_pts, 2),
            "uncertainty_penalty": round(-uncertainty_penalty, 2),
            "quantile_uncertainty_penalty": round(-quantile_penalty, 2),
            "feedback_multiplier": round(fb_mult, 3),
            "feedback_adjustment": round(feedback_adj, 2),
        }

        return RankingAssessment(
            ranking_score=ranking_score,
            quality_level=quality_level,
            score_breakdown=breakdown,
            expected_value_pct=expected_value_pct,
        )
