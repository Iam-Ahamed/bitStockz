"""Swing Trading Engine (1-8 weeks): 12 Institutional & Classical Quantitative Swing Strategies."""

from typing import List, Optional

import numpy as np
import pandas as pd

from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup


def _htf_ok(direction: str, htf_bias: str) -> bool:
    return (direction == "BULLISH" and htf_bias == "BULLISH") or (
        direction == "BEARISH" and htf_bias == "BEARISH"
    )


class _BaseSwingStrategy(BaseStrategy):
    horizon = "swing"
    holding_period = "1-8 weeks"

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
            atr_mult=2.2,
            rr_t1=2.0,
            rr_t2=3.2,
        )
        exp_ret, rr, sl_dist = self._risk_metrics(entry, sl, t1)
        vol_ok = float(t["relative_volume"]) >= 1.1
        htf_ok = _htf_ok(direction, ctx.htf_bias)
        conf_score = min(95.0, base_conf + (8.0 if vol_ok else 0.0) + (12.0 if htf_ok else 0.0))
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
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs, holding_bars=15),
            horizon=self.horizon,
            expected_holding_period=self.holding_period,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            stop_loss_distance_pct=sl_dist,
        )


class WeeklyBosDailyRetestStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_WEEKLY_BOS_DAILY_RETEST"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi40 = df["high"].shift(2).rolling(40, min_periods=10).max()
        lo40 = df["low"].shift(2).rolling(40, min_periods=10).min()
        bull = (df["close"].shift(1) > hi40) & (df["low"] <= hi40 * 1.015) & (df["close"] > hi40)
        bear = (df["close"].shift(1) < lo40) & (df["high"] >= lo40 * 0.985) & (df["close"] < lo40)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        wk = ctx.weekly_df
        if val == 0 and (wk is None or len(wk) < 12):
            return None
        if wk is not None and len(wk) >= 12:
            wk_hi = float(wk["high"].iloc[-10:-1].max())
            wk_lo = float(wk["low"].iloc[-10:-1].min())
            close = float(ctx.technical["close"])
            if close > wk_hi * 0.995 and ctx.htf_bias == "BULLISH":
                return self._finalize(ctx, "BULLISH", sigs, f"Weekly BOS above ₹{wk_hi:.2f} with daily retest", f"Weekly close below ₹{wk_hi:.2f}", 76.0)
            if close < wk_lo * 1.005 and ctx.htf_bias == "BEARISH":
                return self._finalize(ctx, "BEARISH", sigs, f"Weekly BOS below ₹{wk_lo:.2f} with daily retest", f"Weekly close above ₹{wk_lo:.2f}", 76.0)
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, "40-bar structural BOS + retest", "Broken structural pivot failed", 72.0)


class WeeklyDailyOrderBlockStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_WEEKLY_DAILY_ORDER_BLOCK"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["ema_50"]) & (df["low"] <= df["ema_20"] * 1.01) & (df["close"] > df["open"])
        bear = (df["close"] < df["ema_50"]) & (df["high"] >= df["ema_20"] * 0.99) & (df["close"] < df["open"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bull_ob = ctx.smc.get("active_bullish_ob")
        bear_ob = ctx.smc.get("active_bearish_ob")
        if bull_ob and ctx.htf_bias == "BULLISH":
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), f"Daily/Weekly Bullish Order Block ({bull_ob['zone_low']}-{bull_ob['zone_high']})", f"Close below OB ₹{bull_ob['zone_low']}", 72.0)
        if bear_ob and ctx.htf_bias == "BEARISH":
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), f"Daily/Weekly Bearish Order Block ({bear_ob['zone_low']}-{bear_ob['zone_high']})", f"Close above OB ₹{bear_ob['zone_high']}", 72.0)
        return None


class WyckoffAccumulationStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_WYCKOFF_ACCUMULATION"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        rng_45 = (df["high"].rolling(45, min_periods=15).max() - df["low"].rolling(45, min_periods=15).min()) / df["close"]
        obv_rising = df["obv"] > df["obv_ema_20"]
        sos = df["close"] > df["high"].shift(1).rolling(20, min_periods=5).max()
        bull = (rng_45.shift(1) <= 0.18) & obv_rising & (df["cmf_20"] > 0.03) & sos
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "Wyckoff Phase D Sign-of-Strength breakout with rising OBV & CMF>0", "Return back into accumulation range", 75.0)


class WyckoffSpringStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_WYCKOFF_SPRING"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        base_lo = df["low"].shift(3).rolling(35, min_periods=10).min()
        spring = (df["low"].shift(1) < base_lo) & (df["close"] > base_lo) & (df["relative_volume"] >= 1.15)
        return pd.Series(np.where(spring, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "Wyckoff Spring shakeout below range support + high-volume recovery", "Spring low violated on close", 76.0)


class DarvasBoxBreakoutStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_DARVAS_BOX_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        box_hi = df["high"].shift(1).rolling(25, min_periods=10).max()
        box_lo = df["low"].shift(1).rolling(25, min_periods=10).min()
        box_tight = ((box_hi - box_lo) / box_lo) <= 0.14
        bull = box_tight & (df["close"] > box_hi) & (df["relative_volume"] >= 1.3)
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, f"Darvas Box high breakout on {ctx.technical['relative_volume']}x volume", "Close back inside Darvas box top", 73.0)


class MinerviniTrendTemplateStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_MINERVINI_TREND_TEMPLATE"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        sma50 = df["sma_50"]
        sma150 = df["close"].rolling(150, min_periods=50).mean()
        sma200 = df["sma_200"]
        hi252 = df["high"].rolling(252, min_periods=60).max()
        lo252 = df["low"].rolling(252, min_periods=60).min()
        bull = (
            (df["close"] > sma50)
            & (sma50 > sma150)
            & (sma150 > sma200)
            & (sma200 > sma200.shift(20))
            & (df["close"] >= lo252 * 1.25)
            & (df["close"] >= hi252 * 0.75)
        )
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "Minervini Stage-2 Trend Template (Close>SMA50>SMA150>SMA200 rising)", f"Close below SMA50 ₹{ctx.technical['sma_50']}", 77.0)


class VcpBreakoutStrategy(_BaseSwingStrategy):
    """Volatility Contraction Pattern (tightening base ranges + dry-up + pivot breakout)."""

    strategy_name = "SWING_VCP_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        w1 = (df["high"].shift(15).rolling(15, min_periods=5).max() - df["low"].shift(15).rolling(15, min_periods=5).min()) / df["close"]
        w2 = (df["high"].shift(1).rolling(10, min_periods=5).max() - df["low"].shift(1).rolling(10, min_periods=5).min()) / df["close"]
        pivot = df["high"].shift(1).rolling(10, min_periods=5).max()
        bull = (w2 < w1 * 0.75) & (df["close"] > pivot) & (df["close"] > df["ema_50"]) & (df["relative_volume"] >= 1.25)
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "VCP tightening contraction pivot breakout with volume surge", "Pivot low failure", 76.0)


class CanSlimMomentumStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_CANSLIM_MOMENTUM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi252 = df["high"].rolling(252, min_periods=60).max()
        bull = (
            (df["close"] >= hi252 * 0.85)
            & (df["rs_vs_nifty_roc_10"] > 1.0)
            & (df["cmf_20"] > 0.05)
            & (df["close"] > df["ema_50"])
        )
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, f"CAN SLIM-style RS leader ({ctx.technical['rs_vs_nifty_roc_10']:+.2f}%) + CMF>0.05", f"Close below EMA50 ₹{ctx.technical['ema_50']}", 74.0)


class FiftyTwoWeekHighBreakoutStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_52W_HIGH_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi_52w = df["high"].shift(1).rolling(252, min_periods=60).max()
        bull = (df["close"] > hi_52w) & (df["close"].shift(1) <= hi_52w)
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "52-Week High breakout on daily close", "Close back below 52W breakout level", 75.0)


class RelativeStrengthMomentumSwingStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_RELATIVE_STRENGTH_MOMENTUM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["rs_vs_nifty_roc_10"] >= 2.0) & (df["ema_20"] > df["ema_50"]) & (df["close"] > df["ema_20"])
        bear = (df["rs_vs_nifty_roc_10"] <= -2.0) & (df["ema_20"] < df["ema_50"]) & (df["close"] < df["ema_20"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Multi-week Relative Strength vs NIFTY ({ctx.technical['rs_vs_nifty_roc_10']:+.2f}%)", "RS momentum reversal across EMA20", 72.0)


class CupAndHandleStrategy(_BaseSwingStrategy):
    strategy_name = "SWING_CUP_AND_HANDLE"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        cup_hi = df["high"].shift(10).rolling(40, min_periods=15).max()
        cup_lo = df["low"].shift(10).rolling(40, min_periods=15).min()
        cup_depth = (cup_hi - cup_lo) / cup_hi.replace(0.0, np.nan)
        handle_lo = df["low"].shift(1).rolling(8, min_periods=4).min()
        handle_depth = (cup_hi - handle_lo) / cup_hi.replace(0.0, np.nan)
        bull = cup_depth.between(0.10, 0.38) & (handle_depth <= 0.12) & (df["close"] > cup_hi)
        return pd.Series(np.where(bull, 1, 0), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "Cup-and-Handle rim breakout after shallow handle consolidation", "Handle low violated", 74.0)


class TrendlineBreakoutRetestStrategy(_BaseSwingStrategy):
    """Detects break above descending linear-regression swing resistance + retest."""

    strategy_name = "SWING_TRENDLINE_BREAKOUT_RETEST"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        closes = df["close"].to_numpy(dtype=float)
        n = len(df)
        out = np.zeros(n, dtype=int)
        for i in range(30, n):
            seg = closes[i - 30 : i]
            x = np.arange(len(seg), dtype=float)
            slope, intercept = np.polyfit(x, seg, 1)
            proj = slope * len(seg) + intercept
            if slope < 0 and closes[i - 1] > proj and closes[i] > proj and df["low"].iloc[i] <= proj * 1.015:
                out[i] = 1
        return pd.Series(out, index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        if int(sigs.iloc[-1]) != 1:
            return None
        return self._finalize(ctx, "BULLISH", sigs, "Descending trendline breakout and structural retest", "Close back beneath broken trendline", 73.0)


SWING_STRATEGIES: List[BaseStrategy] = [
    WeeklyBosDailyRetestStrategy(),
    WeeklyDailyOrderBlockStrategy(),
    WyckoffAccumulationStrategy(),
    WyckoffSpringStrategy(),
    DarvasBoxBreakoutStrategy(),
    MinerviniTrendTemplateStrategy(),
    VcpBreakoutStrategy(),
    CanSlimMomentumStrategy(),
    FiftyTwoWeekHighBreakoutStrategy(),
    RelativeStrengthMomentumSwingStrategy(),
    CupAndHandleStrategy(),
    TrendlineBreakoutRetestStrategy(),
]
