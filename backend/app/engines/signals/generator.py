"""Signal Generation Engine producing explainable BUY, SELL, and WAIT decisions."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from app.engines.risk.manager import RiskManagementEngine
from app.schemas.signal import HorizonType, SignalAction, SignalOut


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
    ) -> SignalOut:
        """Synthesize multi-engine evidence into an explainable risk-vetted trading signal."""
        component_scores = {
            "technical": float(technical.get("technical_score", 0.0)),
            "price_action": float(price_action.get("price_action_score", 0.0)),
            "smc": float(smc.get("smc_score", 0.0)),
            "ict": float(ict.get("ict_score", 0.0)),
            "mtf": float(mtf.get("mtf_score", 0.0)),
            "ml": float(ml.get("ml_score", 0.0)),
        }

        composite = sum(component_scores[k] * self.WEIGHTS[k] for k in self.WEIGHTS)

        # Incorporate confirmed selected strategy alignment (+4 pts bias) if available
        if best_setup and best_setup.get("confirmed"):
            strat_dir = str(best_setup.get("direction", "")).upper()
            if strat_dir == "BULLISH":
                composite += 4.0
            elif strat_dir == "BEARISH":
                composite -= 4.0

        # Regime discipline: raise bar during high-volatility or unusual markets
        threshold = 28.0 if regime in ("HIGH_VOLATILITY_MARKET", "UNUSUAL_MARKET_CONDITIONS") else 20.0

        if composite >= threshold:
            proposed_action = SignalAction.BUY
        elif composite <= -threshold:
            proposed_action = SignalAction.SELL
        else:
            proposed_action = SignalAction.WAIT

        entry_price = float(technical["close"])
        atr_14 = float(technical["atr_14"])

        risk_plan = self.risk_engine.build_risk_plan(
            action=proposed_action,
            entry_price=entry_price,
            atr_14=atr_14,
            horizon=horizon,
            nearest_support=price_action.get("nearest_support"),
            nearest_resistance=price_action.get("nearest_resistance"),
            avg_daily_turnover_inr=avg_daily_turnover_inr,
        )

        # Capital protection override: downgrade to WAIT if risk plan fails R:R / sizing checks
        final_action = proposed_action
        rationale: List[str] = []
        if proposed_action != SignalAction.WAIT and not risk_plan.approved:
            final_action = SignalAction.WAIT
            rationale.append(f"Downgraded {proposed_action.value} to WAIT: {risk_plan.rejection_reason}")

        # Build transparent human-readable explanation
        rationale.append(
            f"Composite score {composite:+.1f} (Tech {component_scores['technical']:+.0f}, "
            f"SMC {component_scores['smc']:+.0f}, ICT {component_scores['ict']:+.0f}, "
            f"MTF {component_scores['mtf']:+.0f})."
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

        ml_prob = ml.get("bullish_probability")
        if ml_prob is not None:
            rationale.append(
                f"ML out-of-sample ({ml.get('model_type')}): P(up)={ml_prob:.2%}, "
                f"ROC-AUC={ml.get('validation_roc_auc') or 'N/A'}."
            )
        else:
            rationale.append("ML predictor: insufficient historical sample depth; relying on structural & technical confluence.")

        # Confidence combines magnitude of composite score and directional engine agreement
        signs = [np.sign(v) for v in component_scores.values() if abs(v) >= 10.0]
        target_sign = 1.0 if composite >= 0 else -1.0
        agreement = (sum(1 for s in signs if s == target_sign) / len(signs)) if signs else 0.5
        confidence = float(np.clip(abs(composite) * 0.75 + agreement * 25.0, 5.0, 96.0))

        return SignalOut(
            symbol=symbol,
            exchange=exchange,
            horizon=horizon,
            timeframe=timeframe,
            action=final_action,
            confidence_score=round(confidence, 2),
            composite_score=round(composite, 2),
            ml_probability=ml_prob,
            regime=regime,
            risk_plan=risk_plan,
            rationale=rationale,
            component_scores={k: round(v, 2) for k, v in component_scores.items()},
            shap_drivers=ml.get("shap_drivers", {}),
            generated_at=datetime.now(timezone.utc),
        )
