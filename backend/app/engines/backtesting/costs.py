"""Realistic Indian Equity Execution Cost, Slippage, Spread & Market Impact Model."""

import math
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ExecutionCostConfig:
    """Configurable Indian NSE/BSE equity execution & statutory cost parameters."""

    mode: str = "DELIVERY"  # INTRADAY | DELIVERY (Short-Term / Swing uses DELIVERY)
    brokerage_pct: float = 0.0003  # 0.03% default discount broker intraday rate
    brokerage_cap_inr: float = 20.0  # Flat cap per executed order leg
    delivery_brokerage_zero: bool = True  # Discount broker zero delivery brokerage
    stt_intraday_sell_pct: float = 0.00025  # 0.025% on sell side
    stt_delivery_pct: float = 0.001  # 0.1% both buy & sell on delivery
    exchange_txn_pct: float = 0.0000297  # NSE equity ~0.00297% per side
    sebi_turnover_pct: float = 0.000001  # ₹10 per Crore = 0.0001%
    stamp_duty_intraday_buy_pct: float = 0.00003  # 0.003% buy side
    stamp_duty_delivery_buy_pct: float = 0.00015  # 0.015% buy side
    gst_rate: float = 0.18  # 18% GST on brokerage + exchange + SEBI fees
    dp_charge_inr: float = 15.93  # CDSL/NSDL DP sell fee on delivery exits (incl GST)
    half_spread_bps: float = 2.0  # Half bid-ask spread in bps
    base_slippage_bps: float = 3.0  # Baseline fill slippage in bps
    market_impact_coeff: float = 12.0  # Square-root participation impact coefficient (bps)


@dataclass
class LegExecutionResult:
    """Actual simulated execution price & full cost breakdown for one leg (BUY or SELL)."""

    gross_price: float
    effective_price: float
    notional_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_charges_inr: float
    sebi_charges_inr: float
    stamp_duty_inr: float
    gst_inr: float
    dp_charges_inr: float
    spread_slippage_impact_inr: float
    total_cost_inr: float
    effective_slippage_bps: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "brokerage_inr": round(self.brokerage_inr, 2),
            "stt_inr": round(self.stt_inr, 2),
            "exchange_charges_inr": round(self.exchange_charges_inr, 2),
            "sebi_charges_inr": round(self.sebi_charges_inr, 2),
            "stamp_duty_inr": round(self.stamp_duty_inr, 2),
            "gst_inr": round(self.gst_inr, 2),
            "dp_charges_inr": round(self.dp_charges_inr, 2),
            "spread_slippage_impact_inr": round(self.spread_slippage_impact_inr, 2),
            "total_cost_inr": round(self.total_cost_inr, 2),
        }


class ExecutionCostCalculator:
    """Computes realistic Indian statutory taxes, brokerage, spread, slippage & market impact."""

    def __init__(self, config: ExecutionCostConfig | None = None) -> None:
        self.cfg = config or ExecutionCostConfig()

    def estimate_round_trip_cost_bps(
        self,
        notional_inr: float,
        avg_bar_turnover_inr: float = 50_000_000.0,
        mode: str | None = None,
    ) -> float:
        """Estimate total round-trip (entry + exit) cost in basis points for sizing & filtering."""
        if notional_inr <= 0:
            return 0.0
        buy_leg = self.calculate_leg("BUY", notional_inr / max(notional_inr, 1.0), int(max(notional_inr, 1.0)), avg_bar_turnover_inr, mode=mode)
        sell_leg = self.calculate_leg("SELL", notional_inr / max(notional_inr, 1.0), int(max(notional_inr, 1.0)), avg_bar_turnover_inr, mode=mode)
        total = buy_leg.total_cost_inr + sell_leg.total_cost_inr
        return round((total / max(notional_inr, 1.0)) * 10_000.0, 2)

    def calculate_leg(
        self,
        side: str,
        gross_price: float,
        quantity: int,
        avg_bar_turnover_inr: float = 50_000_000.0,
        is_opening: bool = True,
        mode: str | None = None,
    ) -> LegExecutionResult:
        """Compute realistic filled price and itemized Indian regulatory + friction costs."""
        use_mode = (mode or self.cfg.mode).upper()
        is_intraday = use_mode == "INTRADAY"
        notional = max(0.0, float(gross_price) * max(0, int(quantity)))
        side_u = side.upper()

        # 1. Spread + Slippage + Square-Root Market Impact
        participation = notional / max(avg_bar_turnover_inr, 100_000.0)
        impact_bps = min(45.0, self.cfg.market_impact_coeff * math.sqrt(max(participation, 0.0)))
        slip_bps = self.cfg.half_spread_bps + self.cfg.base_slippage_bps + impact_bps
        slip_rate = slip_bps / 10_000.0

        # Adjoining adverse price fill (BUY fills higher, SELL fills lower)
        eff_price = gross_price * (1.0 + slip_rate) if side_u == "BUY" else gross_price * (1.0 - slip_rate)
        spread_slippage_impact_inr = abs(eff_price - gross_price) * quantity

        # 2. Brokerage
        if not is_intraday and self.cfg.delivery_brokerage_zero:
            brokerage = 0.0
        else:
            brokerage = min(self.cfg.brokerage_cap_inr, notional * self.cfg.brokerage_pct) if notional > 0 else 0.0

        # 3. Statutory Indian Taxes & Exchange Fees
        if is_intraday:
            stt = notional * self.cfg.stt_intraday_sell_pct if side_u == "SELL" else 0.0
            stamp_duty = notional * self.cfg.stamp_duty_intraday_buy_pct if side_u == "BUY" else 0.0
            dp_charge = 0.0
        else:
            stt = notional * self.cfg.stt_delivery_pct
            stamp_duty = notional * self.cfg.stamp_duty_delivery_buy_pct if side_u == "BUY" else 0.0
            dp_charge = self.cfg.dp_charge_inr if (side_u == "SELL" and not is_opening and notional > 0) else 0.0

        exch_txn = notional * self.cfg.exchange_txn_pct
        sebi = notional * self.cfg.sebi_turnover_pct
        gst = (brokerage + exch_txn + sebi) * self.cfg.gst_rate

        statutory_total = brokerage + stt + exch_txn + sebi + stamp_duty + gst + dp_charge
        total_cost = statutory_total + spread_slippage_impact_inr

        return LegExecutionResult(
            gross_price=round(gross_price, 4),
            effective_price=round(eff_price, 4),
            notional_inr=round(notional, 2),
            brokerage_inr=round(brokerage, 2),
            stt_inr=round(stt, 2),
            exchange_charges_inr=round(exch_txn, 2),
            sebi_charges_inr=round(sebi, 2),
            stamp_duty_inr=round(stamp_duty, 2),
            gst_inr=round(gst, 2),
            dp_charges_inr=round(dp_charge, 2),
            spread_slippage_impact_inr=round(spread_slippage_impact_inr, 2),
            total_cost_inr=round(total_cost, 2),
            effective_slippage_bps=round(slip_bps, 2),
        )
