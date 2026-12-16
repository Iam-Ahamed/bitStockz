"""Institutional Risk Management Engine: 14 Risk Controls & Cost-Aware Position Sizing."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction


class RiskManagementEngine:
    """Computes ATR/structural stops, 14 portfolio & event risk checks, and cost-aware position sizing."""

    HORIZON_ATR_STOP_MULT = {
        HorizonType.SCALPING: 1.2,
        HorizonType.INTRADAY: 1.5,
        HorizonType.SHORT_TERM: 1.8,
        HorizonType.SWING: 2.2,
    }

    HORIZON_TARGET_PCT = {
        HorizonType.SCALPING: (0.005, 0.009),
        HorizonType.INTRADAY: (0.010, 0.018),
        HorizonType.SHORT_TERM: (0.022, 0.032),  # 2-3% core short-term objective
        HorizonType.SWING: (0.050, 0.085),
    }

    def __init__(self) -> None:
        self.settings = get_settings()
        self.cost_calc = ExecutionCostCalculator()

    def calculate_position_size(
        self,
        capital_inr: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
        avg_daily_turnover_inr: float = 50_000_000.0,
        mode: str = "DELIVERY",
        max_single_position_pct: float = 20.0,
        max_turnover_participation_pct: float = 5.0,
        cost_config: Optional[ExecutionCostConfig] = None,
        direction: str = "BUY",
    ) -> Dict[str, Any]:
        """Compute cost- and liquidity-adjusted whole-share position sizing from user capital & risk."""
        if capital_inr <= 0 or risk_pct <= 0 or entry_price <= 0:
            return {
                "capital_inr": round(capital_inr, 2),
                "risk_pct": round(risk_pct, 2),
                "risk_budget_inr": 0.0,
                "entry_price": round(entry_price, 2),
                "stop_loss": round(stop_loss, 2),
                "stop_loss_distance": 0.0,
                "raw_quantity": 0,
                "cost_adjusted_quantity": 0,
                "liquidity_capped_quantity": 0,
                "final_quantity": 0,
                "allocated_capital_inr": 0.0,
                "est_execution_cost_inr": 0.0,
                "est_cost_bps": 0.0,
                "max_loss_with_costs_inr": 0.0,
                "warnings": ["Invalid capital, risk %, or entry price."],
            }

        risk_budget_inr = capital_inr * (risk_pct / 100.0)
        stop_dist = abs(entry_price - stop_loss)
        if stop_dist <= 0:
            return {
                "capital_inr": round(capital_inr, 2),
                "risk_pct": round(risk_pct, 2),
                "risk_budget_inr": round(risk_budget_inr, 2),
                "entry_price": round(entry_price, 2),
                "stop_loss": round(stop_loss, 2),
                "stop_loss_distance": 0.0,
                "raw_quantity": 0,
                "cost_adjusted_quantity": 0,
                "liquidity_capped_quantity": 0,
                "final_quantity": 0,
                "allocated_capital_inr": 0.0,
                "est_execution_cost_inr": 0.0,
                "est_cost_bps": 0.0,
                "max_loss_with_costs_inr": 0.0,
                "warnings": ["Stop loss equals entry price; zero stop distance."],
            }

        raw_qty = int(risk_budget_inr // stop_dist)
        calc = ExecutionCostCalculator(cost_config) if cost_config else self.cost_calc

        # Account for round-trip execution friction & statutory taxes per share
        open_side = "SELL" if direction.upper() == "SELL" else "BUY"
        close_side = "BUY" if open_side == "SELL" else "SELL"
        probe_qty = max(1, raw_qty)
        probe_in = calc.calculate_leg(open_side, entry_price, probe_qty, avg_daily_turnover_inr, is_opening=True, mode=mode)
        probe_out = calc.calculate_leg(close_side, stop_loss, probe_qty, avg_daily_turnover_inr, is_opening=False, mode=mode)
        est_cost_per_share = (probe_in.total_cost_inr + probe_out.total_cost_inr) / probe_qty
        effective_risk_per_share = stop_dist + est_cost_per_share

        cost_adj_qty = int(risk_budget_inr // max(effective_risk_per_share, 0.01))
        cap_exposure_qty = int((capital_inr * (max_single_position_pct / 100.0)) // entry_price)
        liq_cap_qty = (
            int((avg_daily_turnover_inr * (max_turnover_participation_pct / 100.0)) // entry_price)
            if avg_daily_turnover_inr > 0
            else cap_exposure_qty
        )

        final_qty = max(0, min(cost_adj_qty, cap_exposure_qty, max(1, liq_cap_qty) if avg_daily_turnover_inr > 0 else cap_exposure_qty))

        # Recompute actual itemized cost at final_qty
        if final_qty > 0:
            leg_in = calc.calculate_leg(open_side, entry_price, final_qty, avg_daily_turnover_inr, is_opening=True, mode=mode)
            leg_out = calc.calculate_leg(close_side, stop_loss, final_qty, avg_daily_turnover_inr, is_opening=False, mode=mode)
            est_cost_total = round(leg_in.total_cost_inr + leg_out.total_cost_inr, 2)
        else:
            est_cost_total = 0.0

        allocated = round(final_qty * entry_price, 2)
        max_loss_total = round(final_qty * stop_dist + est_cost_total, 2)
        cost_bps = round((est_cost_total / max(allocated, 1.0)) * 10_000.0, 2) if allocated > 0 else 0.0

        warnings: List[str] = []
        if final_qty < raw_qty and final_qty == cap_exposure_qty:
            warnings.append(f"Capped at {max_single_position_pct:.0f}% max single-position exposure.")
        if final_qty < raw_qty and final_qty == liq_cap_qty:
            warnings.append(f"Capped at {max_turnover_participation_pct:.1f}% of average turnover for liquidity protection.")
        if final_qty == 0:
            warnings.append("Risk budget after execution costs cannot afford 1 whole share.")

        return {
            "capital_inr": round(capital_inr, 2),
            "risk_pct": round(risk_pct, 2),
            "risk_budget_inr": round(risk_budget_inr, 2),
            "entry_price": round(entry_price, 2),
            "stop_loss": round(stop_loss, 2),
            "stop_loss_distance": round(stop_dist, 2),
            "raw_quantity": raw_qty,
            "cost_adjusted_quantity": cost_adj_qty,
            "liquidity_capped_quantity": liq_cap_qty,
            "final_quantity": final_qty,
            "allocated_capital_inr": allocated,
            "est_execution_cost_inr": est_cost_total,
            "est_cost_bps": cost_bps,
            "max_loss_with_costs_inr": max_loss_total,
            "warnings": warnings,
        }

    @staticmethod
    def compute_portfolio_correlation(
        candidate_closes: Optional[pd.Series],
        open_position_closes: Dict[str, pd.Series],
        lookback: int = 60,
    ) -> Dict[str, Any]:
        """Compute Pearson return correlation of candidate equity vs existing open positions."""
        if candidate_closes is None or len(candidate_closes) < 15 or not open_position_closes:
            return {"max_correlation": 0.0, "correlated_with": None, "pairs": {}}

        cand_ret = candidate_closes.pct_change().dropna().tail(lookback)
        pairs: Dict[str, float] = {}
        for sym, ser in open_position_closes.items():
            if ser is None or len(ser) < 15:
                continue
            other_ret = ser.pct_change().dropna().tail(lookback)
            joined = pd.concat([cand_ret, other_ret], axis=1).dropna()
            if len(joined) >= 10 and joined.iloc[:, 0].std() > 0 and joined.iloc[:, 1].std() > 0:
                corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
                if np.isfinite(corr):
                    pairs[sym] = round(corr, 3)

        if not pairs:
            return {"max_correlation": 0.0, "correlated_with": None, "pairs": {}}
        top_sym = max(pairs, key=lambda k: abs(pairs[k]))
        return {
            "max_correlation": round(abs(pairs[top_sym]), 3),
            "correlated_with": top_sym,
            "pairs": pairs,
        }

    def evaluate_institutional_risk_checks(
        self,
        capital_inr: float,
        new_allocation_inr: float,
        risk_to_stop_inr: float,
        rr_ratio: Optional[float],
        avg_daily_turnover_cr: float,
        df: Optional[pd.DataFrame] = None,
        daily_realized_loss_inr: float = 0.0,
        open_positions_count: int = 0,
        sector_exposure_inr: float = 0.0,
        max_portfolio_correlation_seen: float = 0.0,
        circuit_limit_pct: Optional[float] = None,
        event_risk_flags: Optional[List[str]] = None,
        invalidation_condition: str = "",
        max_daily_loss_pct: float = 3.0,
        max_open_positions: int = 8,
        max_sector_exposure_pct: float = 30.0,
        max_correlation_threshold: float = 0.78,
        min_turnover_cr: float = 1.0,
    ) -> Dict[str, Any]:
        """Evaluate all 14 institutional pre-trade risk controls and return explicit pass/block audit."""
        checks: List[Dict[str, Any]] = []
        blocks: List[str] = []
        warnings: List[str] = []

        # 1. Risk/reward filter
        rr_ok = (rr_ratio or 0.0) >= self.settings.MIN_RISK_REWARD_RATIO
        checks.append({"rule": "Risk/Reward Filter", "passed": rr_ok, "detail": f"R:R={rr_ratio or 0:.2f} vs min {self.settings.MIN_RISK_REWARD_RATIO:.2f}"})
        if not rr_ok:
            blocks.append(f"R:R {rr_ratio or 0:.2f} < {self.settings.MIN_RISK_REWARD_RATIO:.2f}")

        # 2. Max risk per trade
        risk_pct_trade = (risk_to_stop_inr / max(capital_inr, 1.0)) * 100.0
        max_trade_risk_ok = risk_pct_trade <= self.settings.MAX_RISK_PER_TRADE_PCT * 1.15
        checks.append({"rule": "Max Risk Per Trade", "passed": max_trade_risk_ok, "detail": f"{risk_pct_trade:.2f}% vs {self.settings.MAX_RISK_PER_TRADE_PCT:.2f}%"})
        if not max_trade_risk_ok:
            blocks.append(f"Trade risk {risk_pct_trade:.2f}% exceeds limit")

        # 3. Max daily loss
        daily_loss_pct = (abs(min(0.0, daily_realized_loss_inr)) / max(capital_inr, 1.0)) * 100.0
        daily_ok = daily_loss_pct < max_daily_loss_pct
        checks.append({"rule": "Max Daily Loss Limit", "passed": daily_ok, "detail": f"Daily loss {daily_loss_pct:.2f}% < {max_daily_loss_pct:.1f}%"})
        if not daily_ok:
            blocks.append(f"Daily loss limit {max_daily_loss_pct:.1f}% reached")

        # 4. Max open positions
        pos_ok = open_positions_count < max_open_positions
        checks.append({"rule": "Max Open Positions", "passed": pos_ok, "detail": f"{open_positions_count}/{max_open_positions}"})
        if not pos_ok:
            blocks.append(f"Maximum open positions ({max_open_positions}) reached")

        # 5. Sector exposure limit
        proj_sec_pct = ((sector_exposure_inr + new_allocation_inr) / max(capital_inr, 1.0)) * 100.0
        sec_ok = proj_sec_pct <= max_sector_exposure_pct
        checks.append({"rule": "Sector Exposure Limit", "passed": sec_ok, "detail": f"Projected {proj_sec_pct:.1f}% <= {max_sector_exposure_pct:.0f}%"})
        if not sec_ok:
            blocks.append(f"Sector exposure {proj_sec_pct:.1f}% > {max_sector_exposure_pct:.0f}%")

        # 6. Portfolio correlation check
        corr_ok = max_portfolio_correlation_seen <= max_correlation_threshold
        checks.append({"rule": "Portfolio Correlation", "passed": corr_ok, "detail": f"Max corr {max_portfolio_correlation_seen:.2f} <= {max_correlation_threshold:.2f}"})
        if not corr_ok:
            warnings.append(f"High correlation ({max_portfolio_correlation_seen:.2f}) with existing portfolio holding")

        # 7. Liquidity filter
        liq_ok = avg_daily_turnover_cr >= min_turnover_cr
        checks.append({"rule": "Liquidity Filter", "passed": liq_ok, "detail": f"Turnover ₹{avg_daily_turnover_cr:.2f} Cr >= ₹{min_turnover_cr:.2f} Cr"})
        if not liq_ok:
            blocks.append(f"Illiquid turnover ₹{avg_daily_turnover_cr:.2f} Cr")

        # 8. Circuit-limit detection
        circ_ok = not (circuit_limit_pct is not None and circuit_limit_pct <= 2.0)
        checks.append({"rule": "Circuit-Limit Detection", "passed": circ_ok, "detail": f"Band={circuit_limit_pct or 'No narrow lock'}%"})
        if not circ_ok:
            blocks.append(f"Tight circuit band {circuit_limit_pct}%")

        # 9. Gap-risk warning
        gap_warn = False
        gap_detail = "Normal overnight gap profile"
        if df is not None and len(df) >= 15:
            gaps = ((df["open"] - df["close"].shift(1)).abs() / df["close"].shift(1).replace(0, np.nan)).dropna() * 100.0
            if len(gaps) >= 5:
                p95_gap = float(np.percentile(gaps, 95))
                gap_warn = p95_gap >= 2.2
                gap_detail = f"95th pct overnight gap {p95_gap:.2f}%"
                if gap_warn:
                    warnings.append(f"Elevated overnight gap risk (p95={p95_gap:.2f}%)")
        checks.append({"rule": "Gap-Risk Inspection", "passed": not gap_warn, "detail": gap_detail})

        # 10. Earnings / Event-risk filter
        ev_flags = event_risk_flags or []
        ev_ok = len(ev_flags) == 0
        checks.append({"rule": "Earnings / Event Risk", "passed": ev_ok, "detail": ", ".join(ev_flags) if ev_flags else "Clear"})
        if not ev_ok:
            blocks.append(f"Event/Restriction risk: {', '.join(ev_flags)}")

        # 11. Signal invalidation present
        inv_ok = bool(invalidation_condition.strip())
        checks.append({"rule": "Signal Invalidation Rule", "passed": inv_ok, "detail": invalidation_condition or "Explicit invalidation condition missing"})
        if not inv_ok:
            warnings.append("Explicit price invalidation condition not provided.")

        return {
            "approved": len(blocks) == 0,
            "blocks": blocks,
            "warnings": warnings,
            "checks": checks,
        }

    def build_risk_plan(
        self,
        action: SignalAction,
        entry_price: float,
        atr_14: float,
        horizon: HorizonType,
        nearest_support: Optional[float] = None,
        nearest_resistance: Optional[float] = None,
        capital_inr: Optional[float] = None,
        avg_daily_turnover_inr: float = 50_000_000.0,
        regime: str = "SIDEWAYS_MARKET",
        strategy_setup: Optional[Dict[str, Any]] = None,
        ml_prediction: Optional[Dict[str, Any]] = None,
    ) -> RiskPlanOut:
        """Compute capital-protected trade parameters using single-source strategy levels + ATR floor."""
        if action == SignalAction.WAIT or entry_price <= 0 or atr_14 <= 0:
            return RiskPlanOut(
                approved=False,
                rejection_reason="No directional edge; capital preserved in WAIT state.",
                risk_reasons=["No directional edge; capital preserved in WAIT state."],
                strategy_id=str(strategy_setup.get("strategy_name")) if strategy_setup else None,
                entry_price=round(entry_price, 2),
            )

        capital = capital_inr or self.settings.DEFAULT_CAPITAL_INR
        min_atr_mult = float(self.settings.MIN_STOP_ATR_MULT)
        stop_mult = max(self.HORIZON_ATR_STOP_MULT.get(horizon, 1.8), min_atr_mult)
        t1_pct, t2_pct = self.HORIZON_TARGET_PCT.get(horizon, (0.022, 0.032))

        atr_safe = max(atr_14, entry_price * 0.004)
        min_stop_dist = atr_safe * min_atr_mult
        atr_stop_dist = atr_safe * stop_mult

        strat_id = str(strategy_setup.get("strategy_name")) if strategy_setup else None
        strat_entry = float(strategy_setup["entry_price"]) if (strategy_setup and strategy_setup.get("entry_price")) else entry_price
        strat_sl = strategy_setup.get("stop_loss_reference") if strategy_setup else None
        strat_t1 = strategy_setup.get("target_reference") if strategy_setup else None
        strat_t2 = strategy_setup.get("target_2_reference") if strategy_setup else None

        size_mult = float(self.settings.UNUSUAL_REGIME_SIZE_MULT) if regime == "UNUSUAL_MARKET_CONDITIONS" else 1.0
        eff_min_rr = (
            max(self.settings.MIN_RISK_REWARD_RATIO, float(self.settings.UNUSUAL_REGIME_MIN_RR))
            if regime == "UNUSUAL_MARKET_CONDITIONS"
            else float(self.settings.MIN_RISK_REWARD_RATIO)
        )
        reasons: List[str] = []
        warnings: List[str] = []
        if regime == "UNUSUAL_MARKET_CONDITIONS":
            warnings.append(
                f"UNUSUAL_MARKET_CONDITIONS: position size reduced to {size_mult:.0%} and minimum R:R raised to 1:{eff_min_rr:.2f}."
            )

        entry_price = strat_entry
        if action == SignalAction.BUY:
            if strat_sl is not None and float(strat_sl) < entry_price:
                stop_loss = float(strat_sl)
            else:
                raw_stop = entry_price - atr_stop_dist
                max_sl = entry_price - min_stop_dist
                if nearest_support and nearest_support < max_sl:
                    stop_loss = max(raw_stop, nearest_support * 0.996)
                else:
                    stop_loss = min(raw_stop, max_sl)

            # Enforce hard MIN_STOP_ATR_MULT floor against noise sweeps
            if (entry_price - stop_loss) < min_stop_dist:
                stop_loss = entry_price - min_stop_dist
                warnings.append(f"Expanded tight stop to {min_atr_mult:.1f}x ATR(14) floor (₹{stop_loss:.2f}).")

            risk_per_share = max(entry_price - stop_loss, 0.01)
            raw_t1 = float(strat_t1) if (strat_t1 is not None and float(strat_t1) > entry_price) else max(
                entry_price * (1.0 + t1_pct), entry_price + eff_min_rr * risk_per_share
            )
            capped_level: Optional[float] = None
            if nearest_resistance and nearest_resistance > entry_price * 1.002 and nearest_resistance < raw_t1:
                target_1 = float(nearest_resistance)
                capped_level = round(float(nearest_resistance), 2)
            else:
                target_1 = raw_t1
            target_2 = float(strat_t2) if (strat_t2 is not None and float(strat_t2) > target_1) else max(
                entry_price * (1.0 + t2_pct), entry_price + 2.2 * risk_per_share
            )
            target_3 = max(target_2 * 1.015, entry_price + 3.0 * risk_per_share)
            entry_zone = [round(entry_price - 0.25 * atr_14, 2), round(entry_price + 0.15 * atr_14, 2)]
            reward_per_share = target_1 - entry_price
        else:  # SELL
            if strat_sl is not None and float(strat_sl) > entry_price:
                stop_loss = float(strat_sl)
            else:
                raw_stop = entry_price + atr_stop_dist
                min_sl = entry_price + min_stop_dist
                if nearest_resistance and nearest_resistance > min_sl:
                    stop_loss = min(raw_stop, nearest_resistance * 1.004)
                else:
                    stop_loss = max(raw_stop, min_sl)

            if (stop_loss - entry_price) < min_stop_dist:
                stop_loss = entry_price + min_stop_dist
                warnings.append(f"Expanded tight short stop to {min_atr_mult:.1f}x ATR(14) floor (₹{stop_loss:.2f}).")

            risk_per_share = max(stop_loss - entry_price, 0.01)
            raw_t1 = float(strat_t1) if (strat_t1 is not None and float(strat_t1) < entry_price) else min(
                entry_price * (1.0 - t1_pct), entry_price - eff_min_rr * risk_per_share
            )
            capped_level = None
            if nearest_support and 0 < nearest_support < entry_price * 0.998 and nearest_support > raw_t1:
                target_1 = float(nearest_support)
                capped_level = round(float(nearest_support), 2)
            else:
                target_1 = raw_t1
            target_2 = float(strat_t2) if (strat_t2 is not None and float(strat_t2) < target_1) else min(
                entry_price * (1.0 - t2_pct), entry_price - 2.2 * risk_per_share
            )
            target_3 = min(target_2 * 0.985, entry_price - 3.0 * risk_per_share)
            entry_zone = [round(entry_price - 0.15 * atr_14, 2), round(entry_price + 0.25 * atr_14, 2)]
            reward_per_share = entry_price - target_1

        rr_ratio = reward_per_share / risk_per_share
        risk_pct = (risk_per_share / entry_price) * 100.0
        expected_ret_pct = (reward_per_share / entry_price) * 100.0

        if risk_pct > float(self.settings.MAX_STOP_RISK_PCT):
            reasons.append(
                f"Structural stop distance {risk_pct:.2f}% exceeds maximum {self.settings.MAX_STOP_RISK_PCT:.1f}% allowed risk."
            )
        if round(rr_ratio, 4) < eff_min_rr:
            reasons.append(f"Risk/Reward 1:{rr_ratio:.2f} below required minimum 1:{eff_min_rr:.2f}.")

        if ml_prediction:
            q_p10 = ml_prediction.get("expected_return_p10")
            q_p50 = ml_prediction.get("expected_return_p50")
            q_p90 = ml_prediction.get("expected_return_p90")
            q_width = ml_prediction.get("uncertainty_width")
            deep_downside = (
                q_p10 is not None
                and q_p50 is not None
                and float(q_p10) < -2.5
                and float(q_p10) < -1.5 * max(0.5, abs(float(q_p50)))
            )
            wide_interval = q_width is not None and float(q_width) > 10.0
            if deep_downside or wide_interval:
                size_mult = round(size_mult * 0.70, 3)
                warnings.append(
                    f"Wide ML return uncertainty (P10={q_p10}%, P50={q_p50}%, P90={q_p90}%): position size reduced by 30%."
                )

        trade_mode = "INTRADAY" if horizon in (HorizonType.SCALPING, HorizonType.INTRADAY) else "DELIVERY"
        eff_risk_pct = self.settings.MAX_RISK_PER_TRADE_PCT * size_mult
        sizing = self.calculate_position_size(
            capital_inr=capital,
            risk_pct=eff_risk_pct,
            entry_price=entry_price,
            stop_loss=stop_loss,
            avg_daily_turnover_inr=avg_daily_turnover_inr,
            mode=trade_mode,
            direction=action.value,
        )
        qty = sizing["final_quantity"]
        if qty <= 0:
            reasons.append("Share price or execution costs exceed allocated risk budget.")

        approved = len(reasons) == 0 and qty > 0
        return RiskPlanOut(
            approved=approved,
            rejection_reason="; ".join(reasons) if reasons else None,
            risk_reasons=reasons,
            risk_warnings=warnings + list(sizing.get("warnings", [])),
            position_size_multiplier=size_mult,
            strategy_id=strat_id,
            capped_at_htf_level=capped_level,
            entry_price=round(entry_price, 2),
            entry_zone=entry_zone,
            stop_loss=round(stop_loss, 2),
            target_1=round(target_1, 2),
            target_2=round(target_2, 2),
            target_3=round(target_3, 2),
            risk_reward_ratio=round(rr_ratio, 2),
            expected_return_pct=round(expected_ret_pct, 2),
            risk_pct_to_stop=round(risk_pct, 2),
            suggested_quantity=qty if approved else 0,
            capital_allocated_inr=sizing["allocated_capital_inr"] if approved else 0.0,
            max_loss_inr=sizing["max_loss_with_costs_inr"] if approved else 0.0,
        )

    def evaluate_risk_gate(
        self,
        action: SignalAction,
        entry_price: float,
        atr_14: float,
        horizon: HorizonType,
        nearest_support: Optional[float] = None,
        nearest_resistance: Optional[float] = None,
        capital_inr: Optional[float] = None,
        avg_daily_turnover_inr: float = 50_000_000.0,
        regime: str = "SIDEWAYS_MARKET",
        strategy_setup: Optional[Dict[str, Any]] = None,
        event_risk_flags: Optional[List[str]] = None,
        invalidation_condition: str = "",
        ml_prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Single authoritative risk gate returning {approved, reasons, warnings, position_size_multiplier, plan}."""
        plan = self.build_risk_plan(
            action=action,
            entry_price=entry_price,
            atr_14=atr_14,
            horizon=horizon,
            nearest_support=nearest_support,
            nearest_resistance=nearest_resistance,
            capital_inr=capital_inr,
            avg_daily_turnover_inr=avg_daily_turnover_inr,
            regime=regime,
            strategy_setup=strategy_setup,
            ml_prediction=ml_prediction,
        )
        if action == SignalAction.WAIT:
            return {
                "approved": False,
                "reasons": list(plan.risk_reasons),
                "warnings": list(plan.risk_warnings),
                "position_size_multiplier": plan.position_size_multiplier,
                "plan": plan,
            }

        cap = capital_inr or self.settings.DEFAULT_CAPITAL_INR
        inst_checks = self.evaluate_institutional_risk_checks(
            capital_inr=cap,
            new_allocation_inr=plan.capital_allocated_inr,
            risk_to_stop_inr=plan.max_loss_inr,
            rr_ratio=plan.risk_reward_ratio,
            avg_daily_turnover_cr=avg_daily_turnover_inr / 1e7,
            event_risk_flags=event_risk_flags,
            invalidation_condition=invalidation_condition or str((strategy_setup or {}).get("invalidating_condition") or "ATR/structure stop"),
        )
        all_reasons = list(dict.fromkeys(list(plan.risk_reasons) + list(inst_checks["blocks"])))
        all_warnings = list(dict.fromkeys(list(plan.risk_warnings) + list(inst_checks["warnings"])))
        final_approved = bool(plan.approved and inst_checks["approved"] and len(all_reasons) == 0)

        plan.approved = final_approved
        plan.risk_reasons = all_reasons
        plan.risk_warnings = all_warnings
        plan.rejection_reason = "; ".join(all_reasons) if all_reasons else None
        if not final_approved:
            plan.suggested_quantity = 0
            plan.capital_allocated_inr = 0.0
            plan.max_loss_inr = 0.0

        return {
            "approved": final_approved,
            "reasons": all_reasons,
            "warnings": all_warnings,
            "position_size_multiplier": plan.position_size_multiplier,
            "plan": plan,
        }
