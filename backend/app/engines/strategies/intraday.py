"""Intraday Engine (5m, 15m, 30m): 10 Institutional Intraday Strategies."""

from typing import List, Optional

import numpy as np
import pandas as pd

from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup


def _htf_ok(direction: str, htf_bias: str) -> bool:
    return (direction == "BULLISH" and htf_bias == "BULLISH") or (
        direction == "BEARISH" and htf_bias == "BEARISH"
    )


class _BaseIntradayStrategy(BaseStrategy):
    horizon = "intraday"
    holding_period = "Same-day intraday (1-5 hours)"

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
            atr_mult=1.5,
            rr_t1=1.8,
            rr_t2=2.8,
        )
        exp_ret, rr, sl_dist = self._risk_metrics(entry, sl, t1)
        vol_ok = float(t["relative_volume"]) >= 1.15
        htf_ok = _htf_ok(direction, ctx.htf_bias)
        conf_score = min(95.0, base_conf + (8.0 if vol_ok else 0.0) + (10.0 if htf_ok else 0.0))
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
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs, holding_bars=6),
            horizon=self.horizon,
            expected_holding_period=self.holding_period,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            stop_loss_distance_pct=sl_dist,
        )


class IctSilverBulletIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_ICT_SILVER_BULLET"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        avg_b = (df["close"] - df["open"]).abs().rolling(20, min_periods=5).mean()
        bull = (df["low"] > df["high"].shift(2)) & ((df["close"] - df["open"]) > 1.5 * avg_b)
        bear = (df["high"] < df["low"].shift(2)) & ((df["open"] - df["close"]) > 1.5 * avg_b)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sb = str(ctx.ict.get("silver_bullet", "NONE"))
        if sb == "NONE":
            return None
        d = "BULLISH" if "BULLISH" in sb else "BEARISH"
        return self._finalize(ctx, d, self.signal_series(ctx), f"ICT {sb} window FVG + displacement", "FVG midpoint invalidated", 74.0)


class VwapTrendContinuationIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_VWAP_TREND_CONTINUATION"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["vwap"]) & (df["ema_9"] > df["ema_20"]) & (df["low"].shift(1) <= df["vwap"].shift(1) * 1.003) & (df["close"] > df["open"])
        bear = (df["close"] < df["vwap"]) & (df["ema_9"] < df["ema_20"]) & (df["high"].shift(1) >= df["vwap"].shift(1) * 0.997) & (df["close"] < df["open"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"VWAP(₹{ctx.technical['vwap']}) trend continuation bounce", f"Close beyond VWAP ₹{ctx.technical['vwap']}", 68.0)


class LiquiditySweepMssIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_LIQUIDITY_SWEEP_MSS"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        p_lo = df["low"].shift(1).rolling(12, min_periods=4).min()
        p_hi = df["high"].shift(1).rolling(12, min_periods=4).max()
        bull = (df["low"].shift(1) < p_lo.shift(1)) & (df["close"] > df["high"].shift(2))
        bear = (df["high"].shift(1) > p_hi.shift(1)) & (df["close"] < df["low"].shift(2))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sweep = str(ctx.smc.get("liquidity_sweep", "NONE"))
        mss = str(ctx.price_action.get("mss_detected", "NONE"))
        if sweep == "NONE" or mss == "NONE":
            return None
        d = "BULLISH" if "BULLISH" in mss else "BEARISH"
        return self._finalize(ctx, d, self.signal_series(ctx), f"{sweep} followed by {mss}", "Swept liquidity extreme breached", 75.0)


class OrbVolumeIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_ORB_VOLUME_CONFIRM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["high"].shift(1)) & (df["relative_volume"] >= 1.35)
        bear = (df["close"] < df["low"].shift(1)) & (df["relative_volume"] >= 1.35)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bks = ctx.price_action.get("breakouts", [])
        if "VOLUME_CONFIRMED_BREAKOUT" in bks and ("ORB_BULL_BREAKOUT" in bks or "ORB_BEAR_BREAKDOWN" in bks):
            d = "BULLISH" if "ORB_BULL_BREAKOUT" in bks else "BEARISH"
            return self._finalize(ctx, d, self.signal_series(ctx), f"ORB + Relative Volume ({ctx.technical['relative_volume']}x)", "Close back inside ORB range", 71.0)
        return None


class OrderBlockRetestIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_ORDER_BLOCK_RETEST"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["open"]) & (df["low"] <= df["ema_20"]) & (df["close"] > df["ema_20"])
        bear = (df["close"] < df["open"]) & (df["high"] >= df["ema_20"]) & (df["close"] < df["ema_20"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        retests = ctx.smc.get("ob_retests", [])
        if not retests:
            return None
        ob = retests[-1]
        d = str(ob["direction"])
        return self._finalize(ctx, d, self.signal_series(ctx), f"{d} Order Block retest ({ob['zone_low']}-{ob['zone_high']})", f"Close through OB zone {ob['zone_low']}-{ob['zone_high']}", 72.0)


class FvgDisplacementIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_FVG_DISPLACEMENT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        avg_b = (df["close"] - df["open"]).abs().rolling(20, min_periods=5).mean()
        bull = (df["low"] > df["high"].shift(2)) & ((df["close"] - df["open"]) > 1.6 * avg_b)
        bear = (df["high"] < df["low"].shift(2)) & ((df["open"] - df["close"]) > 1.6 * avg_b)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        disp = str(ctx.ict.get("displacement", "NONE"))
        if disp == "BULLISH_DISPLACEMENT" and ctx.smc.get("unfilled_bullish_fvg_count", 0) > 0:
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), "Bullish displacement leaving unfilled FVG", "FVG full fill", 71.0)
        if disp == "BEARISH_DISPLACEMENT" and ctx.smc.get("unfilled_bearish_fvg_count", 0) > 0:
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), "Bearish displacement leaving unfilled FVG", "FVG full fill", 71.0)
        return None


class CprBreakoutIntradayStrategy(_BaseIntradayStrategy):
    """Central Pivot Range (CPR): P=(H+L+C)/3, BC=(H+L)/2, TC=2*P-BC."""

    strategy_name = "INTRADAY_CPR_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        p = (df["high"].shift(1) + df["low"].shift(1) + df["close"].shift(1)) / 3.0
        bc = (df["high"].shift(1) + df["low"].shift(1)) / 2.0
        tc = 2.0 * p - bc
        cpr_top = np.maximum(tc, bc)
        cpr_bot = np.minimum(tc, bc)
        bull = (df["close"] > cpr_top) & (df["close"].shift(1) <= cpr_top)
        bear = (df["close"] < cpr_bot) & (df["close"].shift(1) >= cpr_bot)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Central Pivot Range (CPR) breakout ({d})", "Close back inside CPR band", 67.0)


class RelVolumeMomentumIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_RELATIVE_VOLUME_MOMENTUM"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["relative_volume"] >= 1.5) & (df["macd_hist"] > 0) & (df["close"] > df["ema_20"])
        bear = (df["relative_volume"] >= 1.5) & (df["macd_hist"] < 0) & (df["close"] < df["ema_20"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"RelVol={ctx.technical['relative_volume']}x + MACD momentum", "MACD histogram zero-cross", 68.0)


class TrendPullbackIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_TREND_PULLBACK"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["ema_20"] > df["ema_50"]) & (df["low"] <= df["ema_20"] * 1.004) & (df["close"] > df["ema_20"]) & (df["rsi_14"] > 45)
        bear = (df["ema_20"] < df["ema_50"]) & (df["high"] >= df["ema_20"] * 0.996) & (df["close"] < df["ema_20"]) & (df["rsi_14"] < 55)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"EMA20 pullback in EMA20/50 trend", f"Close beyond EMA50 ₹{ctx.technical['ema_50']}", 67.0)


class GapAndGoReversalIntradayStrategy(_BaseIntradayStrategy):
    strategy_name = "INTRADAY_GAP_AND_GO_REVERSAL"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        gap = (df["open"] / df["close"].shift(1)) - 1.0
        gap_and_go_bull = (gap >= 0.005) & (df["close"] > df["open"]) & (df["close"] > df["vwap"])
        gap_rev_bear = (gap >= 0.005) & (df["close"] < df["open"]) & (df["close"] < df["vwap"])
        gap_and_go_bear = (gap <= -0.005) & (df["close"] < df["open"]) & (df["close"] < df["vwap"])
        gap_rev_bull = (gap <= -0.005) & (df["close"] > df["open"]) & (df["close"] > df["vwap"])
        bull = gap_and_go_bull | gap_rev_bull
        bear = gap_and_go_bear | gap_rev_bear
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, "Opening gap continuation/reversal confirmed by VWAP", "Gap fill / VWAP cross", 66.0)


INTRADAY_STRATEGIES: List[BaseStrategy] = [
    IctSilverBulletIntradayStrategy(),
    VwapTrendContinuationIntradayStrategy(),
    LiquiditySweepMssIntradayStrategy(),
    OrbVolumeIntradayStrategy(),
    OrderBlockRetestIntradayStrategy(),
    FvgDisplacementIntradayStrategy(),
    CprBreakoutIntradayStrategy(),
    RelVolumeMomentumIntradayStrategy(),
    TrendPullbackIntradayStrategy(),
    GapAndGoReversalIntradayStrategy(),
]
