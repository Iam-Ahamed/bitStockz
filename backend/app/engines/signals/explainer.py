"""AI Explanation Engine generating factual 'WHY IS THIS STOCK SELECTED?' rationales."""

from typing import Any, Dict, List, Optional

from app.engines.strategies.base import StrategySetup
from app.schemas.signal import RiskPlanOut, SignalAction


class AIExplanationEngine:
    """Produces factual bullet points strictly grounded in detected indicators & models."""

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
    ) -> List[str]:
        reasons: List[str] = []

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

        # 3. Sector & Relative Strength vs NIFTY
        rs_nifty = float(technical.get("rs_vs_nifty_roc_10", 0.0))
        if rs_nifty >= 0.5:
            reasons.append(f"Stock is outperforming NIFTY 50 over 10 bars ({rs_nifty:+.2f}%); sector momentum {sector_momentum_pct:+.2f}%.")
        elif rs_nifty <= -0.5:
            reasons.append(f"Stock is underperforming NIFTY 50 over 10 bars ({rs_nifty:+.2f}%); sector momentum {sector_momentum_pct:+.2f}%.")

        # 4. SMC / Liquidity / OB / FVG detections
        sweep = str(smc.get("liquidity_sweep", "NONE"))
        if sweep != "NONE":
            reasons.append(f"SMC liquidity event detected: {sweep}.")
        bos = smc.get("bos_events", [])
        if bos:
            reasons.append(f"Confirmed SMC Break of Structure: {', '.join(bos)}.")

        # 5. Higher-timeframe MTF alignment
        mtf_q = str(mtf.get("alignment_quality", "NEUTRAL"))
        mtf_w = float(mtf.get("mtf_score", 0.0))
        reasons.append(f"Multi-timeframe alignment is {mtf_q} (weighted score {mtf_w:+.1f}) in {regime} regime.")

        # 6. ML model agreement & readiness honesty
        per_model = ml.get("per_model_metrics") or {}
        if per_model:
            bull_votes = sum(1 for m in per_model.values() if float(m.get("prob_calibrated", 0.5)) >= 0.5)
            total_m = len(per_model)
            xgb_p = per_model.get("xgboost", {}).get("prob_calibrated")
            lgb_p = per_model.get("lightgbm", {}).get("prob_calibrated")
            ready_tag = "validated" if ml.get("production_ready") else "not production-ready"
            reasons.append(
                f"ML Ensemble ({bull_votes}/{total_m} bullish; XGB={xgb_p}, LGBM={lgb_p}) is {ready_tag} "
                f"(OOF AUC={ml.get('validation_roc_auc')})."
            )

        # 7. Strategy & Risk/Reward verification
        if selected_strategy:
            reasons.append(
                f"Dynamic strategy selected: {selected_strategy.strategy_name} "
                f"(OOS Win={selected_strategy.historical_performance.get('win_rate_pct', 0)}% across "
                f"{selected_strategy.historical_performance.get('trades', 0)} trades)."
            )

        if risk_plan.approved and risk_plan.risk_reward_ratio:
            reasons.append(
                f"Expected Target 1 reward (+{risk_plan.expected_return_pct}%) achieves 1:{risk_plan.risk_reward_ratio:.2f} R:R "
                f"above minimum risk threshold."
            )
        elif action == SignalAction.WAIT:
            reasons.append(
                f"WAIT preserved: {risk_plan.rejection_reason or 'Insufficient directional confluence or risk/reward edge.'}"
            )

        return reasons
