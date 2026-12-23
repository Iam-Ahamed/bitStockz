"""Signal Generation Engine producing explainable BUY, SELL, and WAIT decisions."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import get_settings
from app.engines.risk.manager import RiskManagementEngine
from app.engines.signals.entry_quality import EntryQualityEvaluator
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut


class SignalGenerationEngine:
    """Combines Technical, Price Action, SMC, ICT, MTF, ML, and Risk engines."""

    WEIGHTS = {
        "technical": 0.25,
        "price_action": 0.15,
        "smc": 0.20,
        "ict": 0.15,
        "mtf": 0.15,
        "ml": 0.10,
    }

    def __init__(self, risk_engine: RiskManagementEngine | None = None) -> None:
        self.risk_engine = risk_engine or RiskManagementEngine()
        self.settings = get_settings()

    def generate(
        self,
        symbol: str,
        exchange: str,
        horizon: HorizonType,
        timeframe: str,
        regime: str,
        technical: Dict[str, Any],
        price_action: Dict[str, Any],
        smc: Dict[str, Any],
        ict: Dict[str, Any],
        mtf: Dict[str, Any],
        ml: Dict[str, Any],
        best_setup: Optional[Dict[str, Any]] = None,
        avg_daily_turnover_inr: float = 50_000_000.0,
        event_risk_flags: Optional[List[str]] = None,
        market_breadth_pct: float = 50.0,
    ) -> SignalOut:
        """Synthesize multi-engine evidence with ML directional veto, single strategy levels & risk gate."""
        ml_active = ml.get("production_ready") is not False
        component_scores = {
            "technical": float(technical.get("technical_score", 0.0)),
            "price_action": float(price_action.get("price_action_score", 0.0)),
            "smc": float(smc.get("smc_score", 0.0)),
            "ict": float(ict.get("ict_score", 0.0)),
            "mtf": float(mtf.get("mtf_score", 0.0)),
            "ml": float(ml.get("ml_score", 0.0)) if ml_active else 0.0,
        }

        weights = self.settings.SIGNAL_ENGINE_WEIGHTS
        composite = sum(component_scores[k] * weights[k] for k in weights)

        # Incorporate confirmed selected strategy alignment ONLY when statistically confirmed
        strat_bias = float(self.settings.SIGNAL_CONFIRMED_STRATEGY_BIAS)
        if best_setup and best_setup.get("confirmed"):
            strat_dir = str(best_setup.get("direction", "")).upper()
            if strat_dir == "BULLISH":
                composite += strat_bias
            elif strat_dir == "BEARISH":
                composite -= strat_bias

        # Regime discipline: raise bar during high-volatility or unusual markets
        base_thresh = float(self.settings.SIGNAL_BASE_COMPOSITE_THRESHOLD)
        threshold = (
            base_thresh + float(self.settings.UNUSUAL_REGIME_THRESHOLD_BOOST)
            if regime in ("HIGH_VOLATILITY_MARKET", "UNUSUAL_MARKET_CONDITIONS")
            else base_thresh
        )

        if composite >= threshold:
            initial_proposed = SignalAction.BUY
        elif composite <= -threshold:
            initial_proposed = SignalAction.SELL
        else:
            initial_proposed = SignalAction.WAIT

        proposed_action = initial_proposed
        blocking_reasons: List[str] = []

        # Hard ML directional veto: ML disagreement forces non-BUY/SELL -> WAIT
        ml_prob = ml.get("bullish_probability") if ml_active else None
        if ml_prob is not None and proposed_action != SignalAction.WAIT:
            bull_p = float(ml_prob)
            bear_p = 1.0 - bull_p
            per_model = ml.get("per_model_metrics") or {}
            any_cal = bool(per_model) and any(bool(m.get("is_calibrated")) for m in per_model.values())
            positive_rate = ml.get("positive_rate")
            req_bull = (
                float(positive_rate)
                if positive_rate is not None
                else (float(self.settings.MIN_ML_BULLISH_PROB_FOR_BUY) if any_cal else 0.50)
            )
            req_bear = (
                1.0 - float(positive_rate)
                if positive_rate is not None
                else (float(self.settings.MIN_ML_BEARISH_PROB_FOR_SELL) if any_cal else 0.50)
            )
            if proposed_action == SignalAction.BUY and bull_p < req_bull:
                blocking_reasons.append(
                    f"ML veto: bullish probability {bull_p:.1%} < {req_bull:.1%} required threshold (bearish {bear_p:.1%})."
                )
                proposed_action = SignalAction.WAIT
            elif proposed_action == SignalAction.SELL and bear_p < req_bear:
                blocking_reasons.append(
                    f"ML veto: bearish probability {bear_p:.1%} < {req_bear:.1%} required threshold (bullish {bull_p:.1%})."
                )
                proposed_action = SignalAction.WAIT

        # Meta-label veto: the candidate-only model answers "does this trade reach its target
        # before its stop?". It only acts when the meta-labeler was actually validated, so a
        # thin candidate set can never silently block every signal.
        meta_info = (ml.get("meta_label") or {}) if ml_active else {}
        if (
            ml_active
            and self.settings.META_LABEL_ENABLED
            and proposed_action != SignalAction.WAIT
            and str(meta_info.get("status")) == "validated"
        ):
            meta_prob = (
                meta_info.get("bullish_probability")
                if proposed_action == SignalAction.BUY
                else meta_info.get("bearish_probability")
            )
            # Beat the candidate set's own hit rate, not a fixed 50% that a low base rate
            # can never reach.
            meta_side = "long" if proposed_action == SignalAction.BUY else "short"
            side_meta = (meta_info.get("sides") or {}).get(meta_side) or {}
            base_meta = side_meta.get("positive_rate", meta_info.get("positive_rate"))
            min_meta = (
                float(base_meta)
                if base_meta is not None
                else float(self.settings.MIN_META_LABEL_PROB)
            )
            side_validated = (not side_meta) or side_meta.get("status") == "validated"
            if side_validated and meta_prob is not None and float(meta_prob) < min_meta:
                side = "target before stop" if proposed_action == SignalAction.BUY else "target before stop (short)"
                blocking_reasons.append(
                    f"Meta-label veto: P({side}) = {float(meta_prob):.1%} < {min_meta:.1%} required."
                )
                proposed_action = SignalAction.WAIT

        entry_price = float(technical["close"])
        atr_14 = float(technical["atr_14"])

        # Run Phase 2 Entry-Quality Gates (using pre-veto directional thesis so diagnostics are always visible)
        prov_risk_per_share = (
            abs(entry_price - float(best_setup["stop_loss_reference"]))
            if (best_setup and best_setup.get("stop_loss_reference"))
            else max(atr_14 * float(self.settings.MIN_STOP_ATR_MULT), entry_price * 0.005)
        )
        eq_res = EntryQualityEvaluator.evaluate(
            proposed_action=initial_proposed,
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            mtf=mtf,
            risk_per_share=prov_risk_per_share,
            market_breadth_pct=market_breadth_pct,
        )
        if proposed_action != SignalAction.WAIT and not eq_res["all_passed"]:
            # entry_quality_gates already carries each failed gate with its reason. Add one
            # summary line only, so the block list is not a copy of the gate detail.
            blocking_reasons.append("Entry-quality gates failed; see the gate list.")
            proposed_action = SignalAction.WAIT

        # Cap nearest resistance/support barrier into risk gate when entry quality found a closer HTF zone
        eff_resistance = price_action.get("nearest_resistance")
        eff_support = price_action.get("nearest_support")
        if eq_res.get("nearest_barrier"):
            if initial_proposed == SignalAction.BUY:
                eff_resistance = eq_res["nearest_barrier"]
            elif initial_proposed == SignalAction.SELL:
                eff_support = eq_res["nearest_barrier"]

        risk_gate = self.risk_engine.evaluate_risk_gate(
            action=proposed_action,
            entry_price=entry_price,
            atr_14=atr_14,
            horizon=horizon,
            nearest_support=eff_support,
            nearest_resistance=eff_resistance,
            avg_daily_turnover_inr=avg_daily_turnover_inr,
            regime=regime,
            strategy_setup=best_setup,
            event_risk_flags=event_risk_flags,
            ml_prediction=ml,
        )
        risk_plan: RiskPlanOut = risk_gate["plan"]
        risk_plan.entry_type = eq_res["entry_type"]
        risk_plan.limit_entry_price = eq_res["limit_entry_price"]
        if eq_res.get("nearest_barrier") and risk_plan.capped_at_htf_level is None and proposed_action != SignalAction.WAIT:
            risk_plan.capped_at_htf_level = eq_res["nearest_barrier"]

        final_action = proposed_action
        rationale: List[str] = []
        if blocking_reasons:
            # Block reasons have one home: blocking_reasons (and reasons_block after arbitration).
            # Do not copy them into the risk plan, or a screen that shows both prints them twice.
            risk_plan.approved = False
            final_action = SignalAction.WAIT
        elif proposed_action != SignalAction.WAIT and not risk_gate["approved"]:
            final_action = SignalAction.WAIT
            blocking_reasons.extend(risk_gate["reasons"] or [risk_plan.rejection_reason or "Risk gate blocked trade."])
            rationale.append(f"Downgraded {proposed_action.value} to WAIT: {risk_plan.rejection_reason}")

        strat_id = str(best_setup["strategy_name"]) if best_setup else risk_plan.strategy_id

        # Build transparent human-readable explanation
        rationale.append(
            f"Composite score {composite:+.1f} (Tech {component_scores['technical']:+.0f}, "
            f"SMC {component_scores['smc']:+.0f}, ICT {component_scores['ict']:+.0f}, "
            f"MTF {component_scores['mtf']:+.0f}, ML {component_scores['ml']:+.0f})."
        )
        rationale.append(
            f"Price structure: {price_action.get('market_structure')} | "
            f"RSI(14)={technical.get('rsi_14')} | ADX(14)={technical.get('adx_14')}."
        )
        if smc.get("bos_events") or smc.get("liquidity_sweep") != "NONE":
            rationale.append(
                f"SMC context: BOS={smc.get('bos_events') or 'None'}, "
                f"CHoCH={smc.get('choch_detected')}, Sweep={smc.get('liquidity_sweep')}."
            )
        rationale.append(
            f"ICT context: {ict.get('zone')} zone ({ict.get('dealing_position_pct')}% of range), "
            f"Killzone={ict.get('ist_killzone')}."
        )

        signs = [np.sign(v) for v in component_scores.values() if abs(v) >= 10.0]
        target_sign = 1.0 if composite >= 0 else -1.0
        agreement = (sum(1 for s in signs if s == target_sign) / len(signs)) if signs else 0.5
        confidence = float(np.clip(abs(composite) * 0.75 + agreement * 25.0, 5.0, 96.0))
        if blocking_reasons:
            confidence = min(confidence, 45.0)

        return SignalOut(
            symbol=symbol,
            exchange=exchange,
            horizon=horizon,
            timeframe=timeframe,
            action=final_action,
            strategy_id=strat_id,
            strategy_name=strat_id,
            blocking_reasons=blocking_reasons,
            entry_type=eq_res["entry_type"],
            entry_quality_gates=eq_res["gates"],
            beta_adjusted_alpha_pct=eq_res["beta_adjusted_alpha_pct"],
            market_beta=eq_res["market_beta"],
            confidence_score=round(confidence, 2),
            composite_score=round(composite, 2),
            ml_probability=ml_prob,
            regime=regime,
            risk_plan=risk_plan,
            rationale=rationale,
            component_scores={k: round(v, 2) for k, v in component_scores.items()},
            shap_drivers=ml.get("shap_drivers", {}) if ml_active else {},
            generated_at=datetime.now(timezone.utc),
        )
