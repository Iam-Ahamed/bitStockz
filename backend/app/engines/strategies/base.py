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
    if trades > 0 and w_hi < be_wr:
        failures.append(f"95% Wilson interval {w_lo:.1f}–{w_hi:.1f}% is below breakeven {be_wr:.1f}%")

    hp["trades"] = trades
    hp["win_rate_pct"] = round(win_rate, 2)
    hp["wilson_lower_pct"] = w_lo
    hp["wilson_upper_pct"] = w_hi
    hp["breakeven_win_rate_pct"] = be_wr
    hp["avg_return_pct"] = round(avg_ret, 2)
    hp["expectancy_pct"] = round(expectancy, 2)
    hp["profit_factor"] = round(pf, 2)
    # A setup is a candidate only when the point estimate clears costs and profit factor.
    # Its sample then either confirms it (enough trades and an interval that is not wholly
    # below breakeven) or leaves it an IDEA.  Thin or uncertain samples must stay visible
    # instead of collapsing into an indistinguishable WAIT row.
    core_edge_ok = trades > 0 and pf >= min_pf and expectancy > min_exp
    wilson_ok = trades <= 0 or w_hi >= be_wr
    hp["sample_adequate"] = trades >= min_trades
    hp["edge_valid"] = core_edge_ok and wilson_ok
    hp["statistically_valid"] = core_edge_ok and trades >= min_trades and wilson_ok
    hp["idea_eligible"] = core_edge_ok and not hp["statistically_valid"]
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
        eligible = np.flatnonzero((sigs != 0) & (np.arange(n) >= 20) & (np.arange(n) + 1 + holding_bars < n))
        chosen: List[int] = []
        next_allowed = 20
        for idx in eligible:
            if idx >= next_allowed:
                chosen.append(int(idx))
                next_allowed = int(idx) + holding_bars + 1

        if chosen:
            idx = np.asarray(chosen, dtype=int)
            entry = opens[idx + 1].copy()
            entry = np.where(entry > 0, entry, closes[idx])
            exit_p = closes[idx + 1 + holding_bars]
            valid = entry > 0
            idx, entry, exit_p = idx[valid], entry[valid], exit_p[valid]
            sides = sigs[idx]
            qty = np.maximum(1, (100_000.0 // entry).astype(int))
            turnover = pd.Series(closes * vols).rolling(20, min_periods=1).mean().to_numpy()[idx]

            def leg_cost(prices: np.ndarray, quantities: np.ndarray, side: np.ndarray, opening: bool) -> tuple[np.ndarray, np.ndarray]:
                notional = prices * quantities
                participation = notional / np.maximum(turnover, 100_000.0)
                impact_bps = np.minimum(45.0, cost_calc.cfg.market_impact_coeff * np.sqrt(np.maximum(participation, 0.0)))
                slip_bps = cost_calc.cfg.half_spread_bps + cost_calc.cfg.base_slippage_bps + impact_bps
                buy = side
                effective = np.round(prices * np.where(buy, 1.0 + slip_bps / 10_000.0, 1.0 - slip_bps / 10_000.0), 4)
                is_delivery = trade_mode != "INTRADAY"
                if is_delivery:
                    brokerage = np.zeros_like(notional) if cost_calc.cfg.delivery_brokerage_zero else np.minimum(cost_calc.cfg.brokerage_cap_inr, notional * cost_calc.cfg.brokerage_pct)
                    stt = notional * cost_calc.cfg.stt_delivery_pct
                    stamp = np.where(buy, notional * cost_calc.cfg.stamp_duty_delivery_buy_pct, 0.0)
                    dp = np.where((~buy) & (not opening), cost_calc.cfg.dp_charge_inr, 0.0)
                else:
                    brokerage = np.minimum(cost_calc.cfg.brokerage_cap_inr, notional * cost_calc.cfg.brokerage_pct)
                    stt = np.where(~buy, notional * cost_calc.cfg.stt_intraday_sell_pct, 0.0)
                    stamp = np.where(buy, notional * cost_calc.cfg.stamp_duty_intraday_buy_pct, 0.0)
                    dp = np.zeros_like(notional)
                exchange = notional * cost_calc.cfg.exchange_txn_pct
                sebi = notional * cost_calc.cfg.sebi_turnover_pct
                gst = (brokerage + exchange + sebi) * cost_calc.cfg.gst_rate
                statutory = sum(np.round(part, 2) for part in (brokerage, stt, exchange, sebi, stamp, gst, dp))
                return effective, statutory

            entry_buy = sides > 0
            entry_eff, entry_cost = leg_cost(entry, qty, entry_buy, opening=True)
            exit_eff, exit_cost = leg_cost(exit_p, qty, ~entry_buy, opening=False)
            pnl = np.where(entry_buy, (exit_eff - entry_eff) * qty, (entry_eff - exit_eff) * qty) - entry_cost - exit_cost
            returns = ((pnl / np.maximum(entry * qty, 1.0)) * 100.0).tolist()
        else:
            returns = []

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

    @staticmethod
    def _htf_ok(direction: str, htf_bias: str) -> bool:
        return htf_bias == "NEUTRAL" or htf_bias == direction

    def _finalize_setup(
        self,
        ctx: StrategyContext,
        direction: str,
        sigs: pd.Series,
        entry_cond: str,
        inval_cond: str,
        base_conf: float,
        *,
        confirmed: bool = True,
        atr_mult: float = 1.6,
        rr_t1: float = 1.8,
        rr_t2: float = 2.8,
        holding_bars: int = 5,
        vol_threshold: float = 1.15,
        htf_bonus: float = 10.0,
        min_conf: float = 0.0,
        levels: Optional[tuple[float, float, float]] = None,
        hist_perf: Optional[Dict[str, Any]] = None,
        extra_conf_delta: float = 0.0,
        execution_feasibility: Optional[Dict[str, Any]] = None,
        target_probability: Optional[float] = None,
        short_term_evaluation: Optional[Dict[str, Any]] = None,
    ) -> StrategySetup:
        t = ctx.technical
        entry = float(t["close"])
        if levels is not None:
            sl, t1, t2 = levels
        else:
            sl, t1, t2 = self._build_levels(
                direction,
                entry,
                float(t["atr_14"]),
                ctx.price_action.get("nearest_support"),
                ctx.price_action.get("nearest_resistance"),
                atr_mult=atr_mult,
                rr_t1=rr_t1,
                rr_t2=rr_t2,
            )
        exp_ret, rr, sl_dist = self._risk_metrics(entry, sl, t1)
        vol_ok = float(t["relative_volume"]) >= vol_threshold
        htf_ok = self._htf_ok(direction, ctx.htf_bias)
        conf_score = max(
            min_conf,
            min(
                95.0,
                base_conf + (8.0 if vol_ok else 0.0) + (htf_bonus if htf_ok else 0.0) + extra_conf_delta,
            ),
        )
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=conf_score,
            entry_condition=entry_cond,
            entry_price=entry,
            invalidating_condition=inval_cond,
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=(
                hist_perf
                if hist_perf is not None
                else self.evaluate_historical_performance(ctx.enriched_df, sigs, holding_bars=holding_bars)
            ),
            horizon=self.horizon,
            expected_holding_period=self.holding_period,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            stop_loss_distance_pct=sl_dist,
            target_probability=target_probability,
            execution_feasibility=execution_feasibility,
            short_term_evaluation=short_term_evaluation,
        )
