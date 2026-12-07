"""Scalping Engine (1m, 3m, 5m): 10 Strategies + Spread, Liquidity, Slippage & Cost Feasibility."""

from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup

IST = ZoneInfo("Asia/Kolkata")


def _htf_ok(direction: str, htf_bias: str) -> bool:
    return (direction == "BULLISH" and htf_bias == "BULLISH") or (
        direction == "BEARISH" and htf_bias == "BEARISH"
    )


class ScalpingExecutionAnalyzer:
    """Evaluates NSE intraday spread, turnover liquidity, slippage & statutory round-trip costs."""

    @staticmethod
    def evaluate_feasibility(
        ctx: StrategyContext,
        entry_price: float,
        target_price: float,
    ) -> Dict[str, Any]:
        df = ctx.enriched_df
        avg_vol = float(df["volume"].tail(20).mean()) if len(df) >= 5 else 0.0
        bar_turnover_inr = avg_vol * entry_price
        tick_pct = (ctx.tick_size / max(entry_price, 1.0)) * 100.0
        # Estimated bid-ask spread (minimum 1 tick, scaled by intraday ATR volatility)
        atr_pct = float(ctx.technical.get("atr_pct", 0.3))
        est_spread_bps = max(tick_pct * 100.0, min(12.0, atr_pct * 12.0))
        # Slippage rises when bar turnover is low
        est_slippage_bps = 2.0 if bar_turnover_inr >= 5_000_000 else (5.0 if bar_turnover_inr >= 1_000_000 else 12.0)
        # Statutory NSE Intraday costs (brokerage + STT 0.025% sell + exchange txn + GST + stamp ~ 6 bps)
        statutory_cost_bps = 6.0
        total_friction_bps = round(est_spread_bps + est_slippage_bps + statutory_cost_bps, 2)

        expected_move_bps = (abs(target_price - entry_price) / max(entry_price, 1.0)) * 10_000.0
        net_edge_bps = round(expected_move_bps - total_friction_bps, 2)
        liquid_enough = bar_turnover_inr >= 500_000 and avg_vol >= 500
        feasible = liquid_enough and net_edge_bps >= 12.0

        return {
            "feasible": feasible,
            "avg_bar_turnover_inr": round(bar_turnover_inr, 2),
            "estimated_spread_bps": round(est_spread_bps, 2),
            "estimated_slippage_bps": est_slippage_bps,
            "statutory_cost_bps": statutory_cost_bps,
            "total_friction_bps": total_friction_bps,
            "expected_move_bps": round(expected_move_bps, 2),
            "net_edge_bps": net_edge_bps,
            "reason": "Feasible scalping liquidity and net cost edge." if feasible else "Net edge after spread/slippage/taxes too thin or illiquid.",
        }


class _BaseScalpStrategy(BaseStrategy):
    horizon = "scalping"
    holding_period = "5-30 minutes"

    def _finalize(
        self,
        ctx: StrategyContext,
        direction: str,
        sigs: pd.Series,
        entry_cond: str,
        inval_cond: str,
        base_conf: float,
        confirmed: bool = True,
    ) -> StrategySetup:
        t = ctx.technical
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(
            direction,
            entry,
            float(t["atr_14"]),
            ctx.price_action.get("nearest_support"),
            ctx.price_action.get("nearest_resistance"),
            atr_mult=1.2,
            rr_t1=1.6,
            rr_t2=2.4,
        )
        feas = ScalpingExecutionAnalyzer.evaluate_feasibility(ctx, entry, t1)
        exp_ret, rr, sl_dist = self._risk_metrics(entry, sl, t1)
        vol_ok = float(t["relative_volume"]) >= 1.15
        htf_ok = _htf_ok(direction, ctx.htf_bias)
        final_conf = confirmed and bool(feas["feasible"])
        conf_score = min(95.0, base_conf + (8.0 if vol_ok else 0.0) + (8.0 if htf_ok else 0.0) - (20.0 if not feas["feasible"] else 0.0))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=final_conf,
            confidence_score=max(10.0, conf_score),
            entry_condition=entry_cond,
            entry_price=entry,
            invalidating_condition=inval_cond,
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs, holding_bars=4),
            horizon=self.horizon,
            expected_holding_period=self.holding_period,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            stop_loss_distance_pct=sl_dist,
            execution_feasibility=feas,
        )


class VwapReclaimScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_VWAP_RECLAIM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"].shift(1) < df["vwap"].shift(1)) & (df["close"] > df["vwap"]) & (df["relative_volume"] >= 1.1)
        bear = (df["close"].shift(1) > df["vwap"].shift(1)) & (df["close"] < df["vwap"]) & (df["relative_volume"] >= 1.1)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        vwap = ctx.technical["vwap"]
        return self._finalize(ctx, d, sigs, f"Price reclaimed VWAP (₹{vwap}) with volume expansion", f"Close back across VWAP ₹{vwap}", 66.0)


class OrbScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_OPENING_RANGE_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["high"].shift(1)) & (df["relative_volume"] >= 1.25)
        bear = (df["close"] < df["low"].shift(1)) & (df["relative_volume"] >= 1.25)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bks = ctx.price_action.get("breakouts", [])
        if "ORB_BULL_BREAKOUT" not in bks and "ORB_BEAR_BREAKDOWN" not in bks:
            return None
        d = "BULLISH" if "ORB_BULL_BREAKOUT" in bks else "BEARISH"
        return self._finalize(ctx, d, self.signal_series(ctx), f"Opening Range Breakout ({d})", "Re-entry inside opening range", 68.0)


class LiquiditySweepReversalScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_LIQUIDITY_SWEEP_REVERSAL"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        p_lo = df["low"].shift(1).rolling(10, min_periods=3).min()
        p_hi = df["high"].shift(1).rolling(10, min_periods=3).max()
        bull = (df["low"] < p_lo) & (df["close"] > p_lo)
        bear = (df["high"] > p_hi) & (df["close"] < p_hi)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sweep = str(ctx.smc.get("liquidity_sweep", "NONE"))
        if sweep == "NONE":
            return None
        d = "BULLISH" if "SELL_SIDE" in sweep else "BEARISH"
        return self._finalize(ctx, d, self.signal_series(ctx), f"Intraday {sweep} reversal", "Swept wick extreme violated", 70.0)


class Ema920MomentumScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_EMA_9_20_MOMENTUM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["ema_9"] > df["ema_20"]) & (df["close"] > df["ema_9"]) & (df["rsi_14"].between(52, 72))
        bear = (df["ema_9"] < df["ema_20"]) & (df["close"] < df["ema_9"]) & (df["rsi_14"].between(28, 48))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"EMA9/EMA20 momentum alignment with RSI={ctx.technical['rsi_14']}", "Close across EMA20", 64.0)


class FvgRetestScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_FVG_RETEST"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["low"].shift(1) <= df["high"].shift(3)) & (df["close"] > df["open"]) & (df["low"].shift(2) > df["high"].shift(4))
        bear = (df["high"].shift(1) >= df["low"].shift(3)) & (df["close"] < df["open"]) & (df["high"].shift(2) < df["low"].shift(4))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        fvg_b = ctx.smc.get("latest_bullish_fvg")
        fvg_s = ctx.smc.get("latest_bearish_fvg")
        entry = float(ctx.technical["close"])
        if fvg_b and fvg_b["low"] <= entry <= fvg_b["high"] * 1.005:
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), f"Bullish FVG retest ({fvg_b['low']}-{fvg_b['high']})", f"Close below FVG low ₹{fvg_b['low']}", 69.0)
        if fvg_s and fvg_s["low"] * 0.995 <= entry <= fvg_s["high"]:
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), f"Bearish FVG retest ({fvg_s['low']}-{fvg_s['high']})", f"Close above FVG high ₹{fvg_s['high']}", 69.0)
        return None


class PdhPdlBreakoutScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_PDH_PDL_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = df["close"] > df["high"].shift(1).rolling(15, min_periods=3).max()
        bear = df["close"] < df["low"].shift(1).rolling(15, min_periods=3).min()
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bks = ctx.price_action.get("breakouts", [])
        if "PDH_BREAKOUT" in bks:
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), f"Previous Day High breakout (PDH={ctx.price_action.get('pdh')})", f"Close back below PDH ₹{ctx.price_action.get('pdh')}", 67.0)
        if "PDL_BREAKDOWN" in bks:
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), f"Previous Day Low breakdown (PDL={ctx.price_action.get('pdl')})", f"Close back above PDL ₹{ctx.price_action.get('pdl')}", 67.0)
        return None


class VolumeSpikeBreakoutScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_VOLUME_SPIKE_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["relative_volume"] >= 1.8) & (df["close"] > df["high"].shift(1))
        bear = (df["relative_volume"] >= 1.8) & (df["close"] < df["low"].shift(1))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Volume spike ({ctx.technical['relative_volume']}x) breakout", "Breakout candle midpoint failed", 67.0)


class FirstPullbackContinuationScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_FIRST_PULLBACK_CONTINUATION"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["ema_9"] > df["ema_20"]) & (df["close"].shift(1) < df["open"].shift(1)) & (df["close"] > df["open"]) & (df["low"].shift(1) <= df["ema_9"].shift(1) * 1.002)
        bear = (df["ema_9"] < df["ema_20"]) & (df["close"].shift(1) > df["open"].shift(1)) & (df["close"] < df["open"]) & (df["high"].shift(1) >= df["ema_9"].shift(1) * 0.998)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, "First pullback bounce off EMA9 in active micro-trend", "Pullback swing extreme breached", 65.0)


class SupertrendAdxScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_SUPERTREND_ADX"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["supertrend_direction"] == 1) & (df["adx_14"] >= 22.0) & (df["plus_di"] > df["minus_di"])
        bear = (df["supertrend_direction"] == -1) & (df["adx_14"] >= 22.0) & (df["minus_di"] > df["plus_di"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Supertrend + ADX({ctx.technical['adx_14']}) scalp trend", f"Supertrend flip past ₹{ctx.technical['supertrend']}", 66.0)


class FailedBreakoutReversalScalpStrategy(_BaseScalpStrategy):
    strategy_name = "SCALP_FAILED_BREAKOUT_REVERSAL"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi_15 = df["high"].shift(2).rolling(15, min_periods=5).max()
        lo_15 = df["low"].shift(2).rolling(15, min_periods=5).min()
        bear_trap = (df["high"].shift(1) > hi_15) & (df["close"] < hi_15)
        bull_trap = (df["low"].shift(1) < lo_15) & (df["close"] > lo_15)
        return pd.Series(np.where(bull_trap, 1, np.where(bear_trap, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, "Failed range breakout trapped liquidity reversal", "Trap high/low reclaimed", 68.0)


SCALPING_STRATEGIES: List[BaseStrategy] = [
    VwapReclaimScalpStrategy(),
    OrbScalpStrategy(),
    LiquiditySweepReversalScalpStrategy(),
    Ema920MomentumScalpStrategy(),
    FvgRetestScalpStrategy(),
    PdhPdlBreakoutScalpStrategy(),
    VolumeSpikeBreakoutScalpStrategy(),
    FirstPullbackContinuationScalpStrategy(),
    SupertrendAdxScalpStrategy(),
    FailedBreakoutReversalScalpStrategy(),
]
