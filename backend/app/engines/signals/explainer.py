"""AI Explanation Engine generating factual 'WHY IS THIS STOCK SELECTED?' rationales."""

from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.engines.strategies.base import StrategySetup
from app.schemas.signal import RiskPlanOut, SignalAction


class AIExplanationEngine:
    """Produces factual, non-contradictory bullet points strictly from finalized decision state."""

    @staticmethod
    def build_why_selected(
        action: SignalAction,
        regime: str,
        technical: Dict[str, Any],
        price_action: Dict[str, Any],
        smc: Dict[str, Any],
        mtf: Dict[str, Any],
        ml: Dict[str, Any],
        risk_plan: RiskPlanOut,
        selected_strategy: Optional[StrategySetup],
        sector_momentum_pct: float = 0.0,
        blocking_reasons: Optional[List[str]] = None,
        entry_type: Optional[str] = None,
        beta_adjusted_alpha_pct: Optional[float] = None,
    ) -> List[str]:
        reasons: List[str] = []
        settings = get_settings()
        min_trades = int(settings.MIN_STRATEGY_TRADES)

        # 0. One short WAIT marker. The block reasons are listed once, in reasons_block and the
        #    WAIT panel, so they are not copied into this list.
        if action == SignalAction.WAIT and blocking_reasons:
            reasons.append("Decision: WAIT — see the block reasons.")

        # 1. Market structure & EMA alignment
        struct = str(price_action.get("market_structure", "CONSOLIDATION"))
        close = float(technical.get("close", 0.0))
        ema_20 = float(technical.get("ema_20", technical.get("ema_21", 0.0)))
        if close > ema_20 > 0:
            reasons.append(f"Structure is {struct} and price (₹{close:.2f}) holds above EMA 20 (₹{ema_20:.2f}).")
        elif ema_20 > 0:
            reasons.append(f"Structure is {struct} with price (₹{close:.2f}) below EMA 20 (₹{ema_20:.2f}).")

        # 2. Volume confirmation
        rel_vol = float(technical.get("relative_volume", 1.0))
        if rel_vol >= 1.2:
            reasons.append(f"Relative volume ({rel_vol:.2f}x) is above its 20-bar historical baseline.")
        else:
            reasons.append(f"Relative volume ({rel_vol:.2f}x) is muted relative to 20-bar baseline.")

        # 3. Sector & Beta-Adjusted Relative Strength vs NIFTY
        rs_nifty = float(technical.get("rs_vs_nifty_roc_10", 0.0))
        if beta_adjusted_alpha_pct is not None and abs(beta_adjusted_alpha_pct) < 0.25 and abs(rs_nifty) >= 0.5:
            reasons.append(
                f"RS ({rs_nifty:+.2f}%) is mostly beta-driven (beta-adjusted alpha {beta_adjusted_alpha_pct:+.2f}%); sector momentum {sector_momentum_pct:+.2f}%."
            )
        elif rs_nifty >= 0.5:
            reasons.append(f"Stock is outperforming NIFTY 50 over 10 bars ({rs_nifty:+.2f}%); sector momentum {sector_momentum_pct:+.2f}%.")
        elif rs_nifty <= -0.5:
            reasons.append(f"Stock is underperforming NIFTY 50 over 10 bars ({rs_nifty:+.2f}%); sector momentum {sector_momentum_pct:+.2f}%.")

        if entry_type and risk_plan.limit_entry_price:
            reasons.append(
                f"Entry Plan ({entry_type}): target trigger/limit near ₹{risk_plan.limit_entry_price:.2f}."
            )

        # 4. SMC / Liquidity / OB / FVG detections
        sweep = str(smc.get("liquidity_sweep", "NONE"))
        if sweep != "NONE":
            reasons.append(f"SMC liquidity event detected: {sweep}.")
        bos = smc.get("bos_events", [])
        if bos:
            reasons.append(f"Confirmed SMC Break of Structure: {', '.join(bos)}.")

        # 5. Higher-timeframe MTF alignment + lower-TF divergence warnings
        mtf_q = str(mtf.get("alignment_quality", "NEUTRAL"))
        mtf_w = float(mtf.get("mtf_score", 0.0))
        reasons.append(f"Multi-timeframe alignment is {mtf_q} (weighted score {mtf_w:+.1f}) in {regime} regime.")
        for ltf_warn in mtf.get("lower_tf_warnings", []) or []:
            reasons.append(f"MTF Caution: {ltf_warn}")

        # 6. ML model direction & calibration honesty (never cite bearish ML as bullish support)
        per_model = ml.get("per_model_metrics") or {}
        bull_prob = ml.get("bullish_probability")
        prod_ready = bool(ml.get("production_ready"))
        # When an ML veto is a block reason, that line already states the probability.
        ml_vetoed = any(str(r).startswith("ML veto") for r in (blocking_reasons or []))
        if per_model and bull_prob is not None:
            bull_votes = sum(1 for m in per_model.values() if float(m.get("prob_calibrated", 0.5)) >= 0.5)
            total_m = len(per_model)
            xgb_p = per_model.get("xgboost", {}).get("prob_calibrated")
            lgb_p = per_model.get("lightgbm", {}).get("prob_calibrated")
            auc_val = ml.get("validation_roc_auc")
            if float(bull_prob) >= float(settings.MIN_ML_BULLISH_PROB_FOR_BUY):
                ml_status = "validated bullish" if prod_ready else "bullish (unvalidated / < min OOF readiness)"
                prob_note = "" if ml_vetoed else f"P(up)={float(bull_prob):.1%}, "
                reasons.append(
                    f"ML Ensemble is {ml_status}: {bull_votes}/{total_m} bullish ({prob_note}XGB={xgb_p}, LGBM={lgb_p}, OOF AUC={auc_val})."
                )
            elif (1.0 - float(bull_prob)) >= float(settings.MIN_ML_BEARISH_PROB_FOR_SELL):
                ml_status = "validated bearish" if prod_ready else "bearish lean"
                prob_note = "" if ml_vetoed else f"P(down)={1.0 - float(bull_prob):.1%}, "
                reasons.append(
                    f"ML Ensemble is {ml_status}: {total_m - bull_votes}/{total_m} bearish ({prob_note}XGB={xgb_p}, LGBM={lgb_p}, OOF AUC={auc_val})."
                )
            else:
                reasons.append(
                    f"ML Ensemble is neutral/indecisive (P(up)={float(bull_prob):.1%}, {bull_votes}/{total_m} bullish, OOF AUC={auc_val})."
                )

        # 7. Strategy & Risk/Reward verification (strict sample minimum N >= 30)
        if selected_strategy:
            hp = selected_strategy.historical_performance or {}
            trades = int(hp.get("trades", 0) or 0)
            if trades >= min_trades:
                wr = float(hp.get("win_rate_pct", 0.0) or 0.0)
                w_lo = float(hp.get("wilson_lower_pct", 0.0) or 0.0)
                w_hi = float(hp.get("wilson_upper_pct", 0.0) or 0.0)
                pf = float(hp.get("profit_factor", 0.0) or 0.0)
                reasons.append(
                    f"Selected strategy {selected_strategy.strategy_name}: Win {wr:.1f}% (95% Wilson CI {w_lo:.1f}%–{w_hi:.1f}%, PF={pf:.2f}) across {trades} causal trades."
                )
            else:
                reasons.append(
                    f"Selected strategy {selected_strategy.strategy_name} (sample N={trades} < {min_trades}; win-rate stat suppressed)."
                )

        if risk_plan.approved and risk_plan.risk_reward_ratio and action != SignalAction.WAIT:
            size_note = f" at {risk_plan.position_size_multiplier:.0%} reduced regime size" if risk_plan.position_size_multiplier < 1.0 else ""
            reasons.append(
                f"Risk Gate Approved{size_note}: Target 1 (+{risk_plan.expected_return_pct}%) achieves 1:{risk_plan.risk_reward_ratio:.2f} R:R."
            )
        elif action == SignalAction.WAIT and not blocking_reasons:
            reasons.append(
                f"WAIT preserved: {risk_plan.rejection_reason or 'Insufficient directional confluence or risk/reward edge.'}"
            )

        return reasons
