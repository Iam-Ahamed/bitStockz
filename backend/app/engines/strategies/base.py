"""Common Strategy Interface, Context, Setup Schema & Empirical Historical Evaluator."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig


def wilson_confidence_interval(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (low_pct, high_pct) in [0, 100]."""
    if total <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, wins / total))
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    lo = max(0.0, (center - margin) / denom) * 100.0
    hi = min(1.0, (center + margin) / denom) * 100.0
    return round(lo, 2), round(hi, 2)


def assess_historical_edge(hist_perf: Dict[str, Any]) -> Dict[str, Any]:
    """Validate out-of-sample / causal strategy performance against statistical confirmation gates."""
    settings = get_settings()
    min_trades = int(settings.MIN_STRATEGY_TRADES)
    min_pf = float(settings.MIN_STRATEGY_PROFIT_FACTOR)
    min_exp = float(settings.MIN_STRATEGY_EXPECTANCY_PCT)
    z = float(settings.WILSON_Z_SCORE)

    hp = dict(hist_perf or {})
    trades = int(hp.get("trades", 0) or 0)
    win_rate = float(hp.get("win_rate_pct", 0.0) or 0.0)
    pf = float(hp.get("profit_factor", 0.0) or 0.0)
    avg_ret = float(hp.get("avg_return_pct", 0.0) or 0.0)
    expectancy = float(hp.get("expectancy_pct", avg_ret) or 0.0)

    wins_est = int(round((win_rate / 100.0) * trades)) if trades > 0 else 0
    if "wilson_lower_pct" in hp and "wilson_upper_pct" in hp:
        w_lo, w_hi = float(hp["wilson_lower_pct"]), float(hp["wilson_upper_pct"])
    else:
        w_lo, w_hi = wilson_confidence_interval(wins_est, trades, z=z)

    if "breakeven_win_rate_pct" in hp:
        be_wr = float(hp["breakeven_win_rate_pct"])
    else:
        # Derive implied breakeven win rate from win% and profit factor when trade-level returns unavailable:
        # PF = (W * avg_win) / ((1 - W) * avg_loss) => payoff_ratio = avg_win/avg_loss = PF * (1-W)/W
        w_frac = max(1e-4, min(0.9999, win_rate / 100.0))
        if pf > 0 and trades > 0 and win_rate > 0:
            payoff_ratio = pf * (1.0 - w_frac) / w_frac
            be_wr = round((1.0 / (1.0 + max(payoff_ratio, 1e-4))) * 100.0, 2)
        else:
            be_wr = 50.0

    failures: List[str] = []
    if trades < min_trades:
        failures.append(f"Sample {trades} < {min_trades} minimum trades")
    if pf < min_pf:
        failures.append(f"Profit factor {pf:.2f} < {min_pf:.2f}")
    if expectancy <= min_exp:
        failures.append(f"Expectancy {expectancy:+.2f}% <= {min_exp:.2f}% after costs")
    if trades > 0 and w_lo <= be_wr:
        failures.append(f"95% Wilson lower bound {w_lo:.1f}% <= breakeven {be_wr:.1f}%")

    hp["trades"] = trades
    hp["win_rate_pct"] = round(win_rate, 2)
    hp["wilson_lower_pct"] = w_lo
    hp["wilson_upper_pct"] = w_hi
    hp["breakeven_win_rate_pct"] = be_wr
    hp["avg_return_pct"] = round(avg_ret, 2)
    hp["expectancy_pct"] = round(expectancy, 2)
    hp["profit_factor"] = round(pf, 2)
    hp["sample_adequate"] = trades >= min_trades
    hp["statistically_valid"] = len(failures) == 0
    hp["edge_failures"] = failures
    return hp


@dataclass
class StrategyContext:
    """Shared deterministic market snapshot passed to every strategy module."""

    symbol: str
    timeframe: str
    enriched_df: pd.DataFrame
    technical: Dict[str, Any]
    price_action: Dict[str, Any]
    smc: Dict[str, Any]
    ict: Dict[str, Any]
    htf_bias: str = "NEUTRAL"  # BULLISH | BEARISH | NEUTRAL
    horizon: str = "short_term"  # scalping | intraday | short_term | swing
    market_regime: str = "SIDEWAYS_MARKET"
    sector_momentum_pct: float = 0.0
    ml_prob_t1_before_sl: Optional[float] = None
    event_risk_flags: List[str] = field(default_factory=list)
    tick_size: float = 0.05
    daily_df: Optional[pd.DataFrame] = None
    weekly_df: Optional[pd.DataFrame] = None


@dataclass
class StrategySetup:
    """Standardized scored strategy detection output across all horizons."""

    strategy_name: str
    detection_timestamp: str
    timeframe: str
    direction: str  # BULLISH | BEARISH
    confirmed: bool
    confidence_score: float
    entry_condition: str
    entry_price: float
    invalidating_condition: str
    stop_loss_reference: float
    target_reference: float
    target_2_reference: float
    volume_confirmation: bool
    higher_timeframe_confirmation: bool
    historical_performance: Dict[str, Any] = field(default_factory=dict)
    horizon: str = "general"
    expected_holding_period: str = "2-7 trading days"
    expected_return_pct: float = 0.0
    risk_reward_ratio: float = 0.0
    stop_loss_distance_pct: float = 0.0
    target_probability: Optional[float] = None
    execution_feasibility: Optional[Dict[str, Any]] = None
    short_term_evaluation: Optional[Dict[str, Any]] = None
    selection_score: float = 0.0


class BaseStrategy(ABC):
    """Extensible strategy contract enabling zero-friction plugin registration."""

    strategy_name: str = "UnnamedStrategy"
    horizon: str = "general"
    holding_period: str = "2-7 trading days"

    @abstractmethod
    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        """Return vectorized bar-by-bar integer series (+1 bullish, -1 bearish, 0 none)."""

    @abstractmethod
    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        """Evaluate latest confirmed/candidate setup on ctx.enriched_df."""

    def evaluate_historical_performance(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        holding_bars: int = 5,
    ) -> Dict[str, Any]:
        """Measure causal next-open, India-cost-adjusted win rate, expectancy, Wilson CI & profit factor."""
        if df is None or len(df) < 35 or signals is None or signals.empty:
            return assess_historical_edge({"trades": 0, "win_rate_pct": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0})

        opens = df["open"].to_numpy(dtype=float) if "open" in df.columns else df["close"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        vols = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.full(len(df), 500_000.0)
        sigs = signals.to_numpy(dtype=int)
        n = len(closes)

        trade_mode = "INTRADAY" if self.horizon in ("scalping", "intraday") else "DELIVERY"
        cost_calc = ExecutionCostCalculator(ExecutionCostConfig(mode=trade_mode))
        returns: List[float] = []

        i = 20
        while i + 1 + holding_bars < n:
            if sigs[i] != 0:
                entry = opens[i + 1] if opens[i + 1] > 0 else closes[i]
                exit_p = closes[i + 1 + holding_bars]
                if entry <= 0:
                    i += 1
                    continue
                avg_turn = float(np.mean(closes[max(0, i - 19) : i + 1] * vols[max(0, i - 19) : i + 1]))
                side_open = "BUY" if sigs[i] > 0 else "SELL"
                side_close = "SELL" if sigs[i] > 0 else "BUY"
                ref_qty = max(1, int(100_000.0 // entry))
                leg_in = cost_calc.calculate_leg(side_open, entry, ref_qty, avg_turn, is_opening=True, mode=trade_mode)
                leg_out = cost_calc.calculate_leg(side_close, exit_p, ref_qty, avg_turn, is_opening=False, mode=trade_mode)
                if sigs[i] > 0:
                    net_pnl = (leg_out.effective_price - leg_in.effective_price) * ref_qty - (
                        leg_in.brokerage_inr + leg_in.stt_inr + leg_in.exchange_charges_inr + leg_in.sebi_charges_inr + leg_in.stamp_duty_inr + leg_in.gst_inr
                        + leg_out.brokerage_inr + leg_out.stt_inr + leg_out.exchange_charges_inr + leg_out.sebi_charges_inr + leg_out.gst_inr + leg_out.dp_charges_inr
                    )
                else:
                    net_pnl = (leg_in.effective_price - leg_out.effective_price) * ref_qty - (
                        leg_in.brokerage_inr + leg_in.stt_inr + leg_in.exchange_charges_inr + leg_in.sebi_charges_inr + leg_in.gst_inr
                        + leg_out.brokerage_inr + leg_out.stt_inr + leg_out.exchange_charges_inr + leg_out.sebi_charges_inr + leg_out.stamp_duty_inr + leg_out.gst_inr
                    )
                ret = (net_pnl / max(entry * ref_qty, 1.0)) * 100.0
                returns.append(ret)
                i += holding_bars + 1
            else:
                i += 1

        if not returns:
            return assess_historical_edge({"trades": 0, "win_rate_pct": 0.0, "avg_return_pct": 0.0, "profit_factor": 0.0})

        wins = [r for r in returns if r > 0]
        losses = [abs(r) for r in returns if r < 0]
        n_trades = len(returns)
        p_win = len(wins) / n_trades
        win_rate = p_win * 100.0
        avg_ret = float(np.mean(returns))
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        expectancy = p_win * avg_win - (1.0 - p_win) * avg_loss
        pf = (sum(wins) / sum(losses)) if losses else (99.99 if wins else 0.0)
        w_lo, w_hi = wilson_confidence_interval(len(wins), n_trades, z=float(get_settings().WILSON_Z_SCORE))
        payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else 2.0
        be_wr = round((1.0 / (1.0 + max(payoff_ratio, 1e-4))) * 100.0, 2)

        return assess_historical_edge(
            {
                "trades": n_trades,
                "win_rate_pct": round(win_rate, 2),
                "wilson_lower_pct": w_lo,
                "wilson_upper_pct": w_hi,
                "breakeven_win_rate_pct": be_wr,
                "avg_return_pct": round(avg_ret, 2),
                "expectancy_pct": round(expectancy, 2),
                "profit_factor": round(float(pf), 2),
            }
        )

    @staticmethod
    def _build_levels(
        direction: str,
        entry: float,
        atr: float,
        support: Optional[float] = None,
        resistance: Optional[float] = None,
        atr_mult: float = 1.6,
        rr_t1: float = 1.8,
        rr_t2: float = 2.8,
    ) -> tuple[float, float, float]:
        settings = get_settings()
        min_atr_mult = float(settings.MIN_STOP_ATR_MULT)
        eff_mult = max(atr_mult, min_atr_mult)
        atr_safe = max(atr, entry * 0.004)
        min_stop_dist = min_atr_mult * atr_safe

        if direction == "BULLISH":
            raw_sl = entry - eff_mult * atr_safe
            # Structural support cannot tighten stop below MIN_STOP_ATR_MULT * ATR noise floor
            max_allowed_sl = entry - min_stop_dist
            cand_sl = (support * 0.996) if (support and support < max_allowed_sl) else raw_sl
            sl = round(min(max_allowed_sl, max(raw_sl, cand_sl)), 2)
            risk = max(entry - sl, min_stop_dist)
            t1 = round(entry + rr_t1 * risk, 2)
            t2 = round(entry + rr_t2 * risk, 2)
        else:
            raw_sl = entry + eff_mult * atr_safe
            min_allowed_sl = entry + min_stop_dist
            cand_sl = (resistance * 1.004) if (resistance and resistance > min_allowed_sl) else raw_sl
            sl = round(max(min_allowed_sl, min(raw_sl, cand_sl)), 2)
            risk = max(sl - entry, min_stop_dist)
            t1 = round(entry - rr_t1 * risk, 2)
            t2 = round(entry - rr_t2 * risk, 2)
        return sl, t1, t2

    @staticmethod
    def _risk_metrics(entry: float, sl: float, t1: float) -> tuple[float, float, float]:
        if entry <= 0:
            return 0.0, 0.0, 0.0
        risk = max(abs(entry - sl), 1e-6)
        reward = abs(t1 - entry)
        exp_ret = (reward / entry) * 100.0
        sl_dist = (risk / entry) * 100.0
        rr = reward / risk
        return round(exp_ret, 2), round(rr, 2), round(sl_dist, 2)
