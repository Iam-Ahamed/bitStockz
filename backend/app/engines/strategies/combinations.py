"""Ten Independently Testable Quantitative Combination Strategy Modules."""

from typing import Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup


def _htf_match(direction: str, htf_bias: str) -> bool:
    return (direction == "BULLISH" and htf_bias == "BULLISH") or (
        direction == "BEARISH" and htf_bias == "BEARISH"
    )


class EmaVwapRsiStrategy(BaseStrategy):
    """1. EMA 9 + EMA 20 + VWAP + RSI momentum alignment."""

    strategy_name = "EMA_9_20_VWAP_RSI"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["ema_9"] > df["ema_20"]) & (df["close"] > df["vwap"]) & (df["rsi_14"].between(50, 70))
        bear = (df["ema_9"] < df["ema_20"]) & (df["close"] < df["vwap"]) & (df["rsi_14"].between(30, 50))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        direction = "BULLISH" if val > 0 else "BEARISH"
        t = ctx.technical
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]), ctx.price_action.get("nearest_support"), ctx.price_action.get("nearest_resistance"))
        vol_ok = float(t["relative_volume"]) >= 1.1
        htf_ok = _htf_match(direction, ctx.htf_bias)
        conf = 62.0 + (10.0 if vol_ok else 0.0) + (12.0 if htf_ok else 0.0)
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=True,
            confidence_score=min(95.0, conf),
            entry_condition=f"EMA9({t['ema_9']}) {'>' if val > 0 else '<'} EMA20({t['ema_20']}), Price vs VWAP({t['vwap']}), RSI={t['rsi_14']}",
            entry_price=entry,
            invalidating_condition=f"Close {'below' if val > 0 else 'above'} VWAP ({t['vwap']}) or EMA9/20 cross reversal",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class SupertrendAdxVolumeStrategy(BaseStrategy):
    """2. Supertrend + ADX + Volume trend-conviction setup."""

    strategy_name = "SUPERTREND_ADX_VOLUME"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["supertrend_direction"] == 1) & (df["adx_14"] >= 20.0) & (df["plus_di"] > df["minus_di"]) & (df["relative_volume"] >= 1.1)
        bear = (df["supertrend_direction"] == -1) & (df["adx_14"] >= 20.0) & (df["minus_di"] > df["plus_di"]) & (df["relative_volume"] >= 1.1)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        direction = "BULLISH" if val > 0 else "BEARISH"
        t = ctx.technical
        entry = float(t["close"])
        atr_val = float(t["atr_14"])
        min_dist = float(get_settings().MIN_STOP_ATR_MULT) * max(atr_val, entry * 0.004)
        st_lvl = float(t["supertrend"])
        fallback_sl, _, _ = self._build_levels(direction, entry, atr_val)
        if val > 0:
            sl = min(st_lvl, entry - min_dist) if st_lvl < entry else fallback_sl
        else:
            sl = max(st_lvl, entry + min_dist) if st_lvl > entry else fallback_sl
        sl = round(sl, 2)
        risk = max(abs(entry - sl), entry * 0.003)
        t1 = round(entry + 1.8 * risk if val > 0 else entry - 1.8 * risk, 2)
        t2 = round(entry + 2.8 * risk if val > 0 else entry - 2.8 * risk, 2)
        htf_ok = _htf_match(direction, ctx.htf_bias)
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=True,
            confidence_score=min(95.0, 68.0 + (12.0 if htf_ok else 0.0)),
            entry_condition=f"Supertrend({'BULL' if val > 0 else 'BEAR'}) + ADX({t['adx_14']})>=20 + RelVol({t['relative_volume']}x)",
            entry_price=entry,
            invalidating_condition=f"Supertrend flip past ₹{st_lvl}",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=True,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class BollingerSqueezeMacdStrategy(BaseStrategy):
    """3. Bollinger Squeeze + MACD + Volume expansion setup."""

    strategy_name = "BOLLINGER_SQUEEZE_MACD_VOLUME"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        prior_squeeze = df["bollinger_squeeze"].rolling(5, min_periods=1).max().shift(1).fillna(0).astype(bool)
        bull = prior_squeeze & (df["close"] > df["bb_upper"]) & (df["macd_hist"] > 0)
        bear = prior_squeeze & (df["close"] < df["bb_lower"]) & (df["macd_hist"] < 0)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        # Also detect active pre-breakout squeeze as unconfirmed watch
        is_squeezing = bool(ctx.technical.get("bollinger_squeeze", False))
        if val == 0 and not is_squeezing:
            return None

        t = ctx.technical
        confirmed = val != 0
        direction = "BULLISH" if (val > 0 or (val == 0 and float(t["macd_hist"]) >= 0)) else "BEARISH"
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        vol_ok = float(t["relative_volume"]) >= 1.3
        htf_ok = _htf_match(direction, ctx.htf_bias)
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=72.0 if confirmed else 42.0,
            entry_condition="Bollinger inside Keltner squeeze firing with MACD histogram expansion",
            entry_price=entry,
            invalidating_condition="Price falls back inside Bollinger midpoint (SMA20)",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class VwapReclaimSweepChochStrategy(BaseStrategy):
    """4. VWAP Reclaim + Liquidity Sweep + CHoCH institutional reversal."""

    strategy_name = "VWAP_RECLAIM_SWEEP_CHOCH"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        reclaim_bull = (df["close"].shift(1) < df["vwap"].shift(1)) & (df["close"] > df["vwap"])
        reclaim_bear = (df["close"].shift(1) > df["vwap"].shift(1)) & (df["close"] < df["vwap"])
        return pd.Series(np.where(reclaim_bull, 1, np.where(reclaim_bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        t = ctx.technical
        smc = ctx.smc
        df = ctx.enriched_df
        reclaim_bull = float(df["close"].iloc[-2]) <= float(df["vwap"].iloc[-2]) and float(t["close"]) > float(t["vwap"])
        reclaim_bear = float(df["close"].iloc[-2]) >= float(df["vwap"].iloc[-2]) and float(t["close"]) < float(t["vwap"])

        bull_confluence = (reclaim_bull or float(t["close"]) > float(t["vwap"])) and (
            "SELL_SIDE" in str(smc.get("liquidity_sweep")) or smc.get("choch_detected") == "BULLISH_CHOCH"
        )
        bear_confluence = (reclaim_bear or float(t["close"]) < float(t["vwap"])) and (
            "BUY_SIDE" in str(smc.get("liquidity_sweep")) or smc.get("choch_detected") == "BEARISH_CHOCH"
        )
        if not bull_confluence and not bear_confluence:
            return None

        direction = "BULLISH" if bull_confluence else "BEARISH"
        confirmed = bool(
            ("SWEEP" in str(smc.get("liquidity_sweep")) and "CHOCH" in str(smc.get("choch_detected")))
            or (reclaim_bull or reclaim_bear)
        )
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        vol_ok = float(t["relative_volume"]) >= 1.2
        htf_ok = _htf_match(direction, ctx.htf_bias)
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=76.0 if confirmed else 48.0,
            entry_condition=f"VWAP reclaim + {smc.get('liquidity_sweep')} + {smc.get('choch_detected')}",
            entry_price=entry,
            invalidating_condition=f"Loss of VWAP (₹{t['vwap']}) or swept extreme breached",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(df, self.signal_series(ctx)),
        )


class RsiObvDivergenceSupportStrategy(BaseStrategy):
    """5. RSI Divergence + OBV Divergence + Horizontal Support/Resistance."""

    strategy_name = "RSI_OBV_DIVERGENCE_SUPPORT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        p_low_new = df["low"] <= df["low"].rolling(14, min_periods=5).min().shift(1)
        rsi_higher = df["rsi_14"] > df["rsi_14"].rolling(14, min_periods=5).min().shift(1) + 2.0
        obv_higher = df["obv"] > df["obv"].rolling(14, min_periods=5).min().shift(1)
        bull = p_low_new & rsi_higher & obv_higher

        p_high_new = df["high"] >= df["high"].rolling(14, min_periods=5).max().shift(1)
        rsi_lower = df["rsi_14"] < df["rsi_14"].rolling(14, min_periods=5).max().shift(1) - 2.0
        obv_lower = df["obv"] < df["obv"].rolling(14, min_periods=5).max().shift(1)
        bear = p_high_new & rsi_lower & obv_lower
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        recent = sigs.tail(3)
        val = int(recent[recent != 0].iloc[-1]) if (recent != 0).any() else 0
        if val == 0:
            return None
        direction = "BULLISH" if val > 0 else "BEARISH"
        t = ctx.technical
        entry = float(t["close"])
        sup = float(ctx.price_action.get("nearest_support", entry * 0.98))
        res = float(ctx.price_action.get("nearest_resistance", entry * 1.02))
        near_level = (val > 0 and abs(entry - sup) / entry <= 0.025) or (val < 0 and abs(res - entry) / entry <= 0.025)
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]), sup, res)
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=near_level,
            confidence_score=70.0 if near_level else 45.0,
            entry_condition="Bullish/Bearish RSI + OBV divergence anchored at S/R zone",
            entry_price=entry,
            invalidating_condition=f"Break beyond S/R boundary (S={sup}, R={res})",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=float(t["relative_volume"]) >= 1.0,
            higher_timeframe_confirmation=_htf_match(direction, ctx.htf_bias),
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class AnchoredVwapVpObStrategy(BaseStrategy):
    """6. Anchored VWAP + Volume Profile (POC/VAL/VAH) + Order Block confluence."""

    strategy_name = "ANCHORED_VWAP_VP_ORDER_BLOCK"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["anchored_vwap"]) & (df["close"].shift(1) <= df["anchored_vwap"].shift(1) * 1.005)
        bear = (df["close"] < df["anchored_vwap"]) & (df["close"].shift(1) >= df["anchored_vwap"].shift(1) * 0.995)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        t = ctx.technical
        entry = float(t["close"])
        avwap = float(t["anchored_vwap"])
        poc = float(t["vp_poc"])
        bull_ob = ctx.smc.get("active_bullish_ob")
        bear_ob = ctx.smc.get("active_bearish_ob")

        bull_ok = entry >= avwap and entry >= poc * 0.995 and bull_ob is not None and entry >= bull_ob["zone_low"]
        bear_ok = entry <= avwap and entry <= poc * 1.005 and bear_ob is not None and entry <= bear_ob["zone_high"]
        if not bull_ok and not bear_ok:
            return None

        direction = "BULLISH" if bull_ok else "BEARISH"
        confirmed = (bull_ok and abs(entry - avwap) / entry <= 0.03) or (bear_ok and abs(entry - avwap) / entry <= 0.03)
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=74.0 if confirmed else 46.0,
            entry_condition=f"Anchored VWAP(₹{avwap}) + Volume Profile POC(₹{poc}) + Order Block alignment",
            entry_price=entry,
            invalidating_condition=f"Close beyond Anchored VWAP ₹{avwap} and OB boundary",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=float(t["relative_volume"]) >= 1.1,
            higher_timeframe_confirmation=_htf_match(direction, ctx.htf_bias),
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, self.signal_series(ctx)),
        )


class AtrDonchianRsStrategy(BaseStrategy):
    """7. ATR Breakout + Donchian Channel + Relative Strength vs NIFTY."""

    strategy_name = "ATR_DONCHIAN_RS_NIFTY"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        prev_dc_hi = df["donchian_upper_20"].shift(1)
        prev_dc_lo = df["donchian_lower_20"].shift(1)
        range_exp = (df["high"] - df["low"]) > 1.25 * df["atr_14"]
        bull = (df["close"] > prev_dc_hi) & range_exp & (df["rs_vs_nifty_roc_10"] >= 0.0)
        bear = (df["close"] < prev_dc_lo) & range_exp & (df["rs_vs_nifty_roc_10"] <= 0.0)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        direction = "BULLISH" if val > 0 else "BEARISH"
        t = ctx.technical
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=True,
            confidence_score=73.0,
            entry_condition=f"Donchian(20) breakout with >1.25x ATR expansion & RS vs NIFTY={t['rs_vs_nifty_roc_10']}%",
            entry_price=entry,
            invalidating_condition="Close back inside Donchian 20-bar midpoint",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=float(t["relative_volume"]) >= 1.2,
            higher_timeframe_confirmation=_htf_match(direction, ctx.htf_bias),
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class Ema20PullbackFvgEngulfingStrategy(BaseStrategy):
    """8. EMA 20 Pullback + FVG + Bullish/Bearish Engulfing."""

    strategy_name = "EMA20_PULLBACK_FVG_ENGULFING"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        body = df["close"] - df["open"]
        prev_body = body.shift(1)
        bull_eng = (prev_body < 0) & (body > 0) & (df["close"] > df["open"].shift(1)) & (df["open"] <= df["close"].shift(1))
        bear_eng = (prev_body > 0) & (body < 0) & (df["close"] < df["open"].shift(1)) & (df["open"] >= df["close"].shift(1))
        near_ema20 = (df["low"] <= df["ema_20"] * 1.01) & (df["high"] >= df["ema_20"] * 0.99)
        bull = near_ema20 & bull_eng & (df["close"] > df["ema_50"])
        bear = near_ema20 & bear_eng & (df["close"] < df["ema_50"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        patterns = ctx.price_action.get("candlestick_patterns", [])
        fvg_bull = ctx.smc.get("unfilled_bullish_fvg_count", 0) > 0
        fvg_bear = ctx.smc.get("unfilled_bearish_fvg_count", 0) > 0
        if val == 0 and not ("BULLISH_ENGULFING" in patterns and fvg_bull) and not ("BEARISH_ENGULFING" in patterns and fvg_bear):
            return None

        direction = "BULLISH" if (val > 0 or "BULLISH_ENGULFING" in patterns) else "BEARISH"
        confirmed = (direction == "BULLISH" and fvg_bull) or (direction == "BEARISH" and fvg_bear)
        t = ctx.technical
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=75.0 if confirmed else 47.0,
            entry_condition="EMA20 pullback + unfilled Fair Value Gap + Engulfing confirmation",
            entry_price=entry,
            invalidating_condition=f"Engulfing candle low/high violated past EMA20 (₹{t['ema_20']})",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=float(t["relative_volume"]) >= 1.15,
            higher_timeframe_confirmation=_htf_match(direction, ctx.htf_bias),
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )


class OrbVwapRelVolStrategy(BaseStrategy):
    """9. Opening Range Breakout (ORB) / PDH-PDL Breakout + VWAP + Relative Volume."""

    strategy_name = "ORB_VWAP_REL_VOLUME"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["high"].shift(1)) & (df["close"] > df["vwap"]) & (df["relative_volume"] >= 1.4)
        bear = (df["close"] < df["low"].shift(1)) & (df["close"] < df["vwap"]) & (df["relative_volume"] >= 1.4)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        breakouts = ctx.price_action.get("breakouts", [])
        t = ctx.technical
        entry = float(t["close"])
        vwap = float(t["vwap"])
        rel_vol = float(t["relative_volume"])

        bull = any(b in breakouts for b in ("ORB_BULL_BREAKOUT", "PDH_BREAKOUT")) and entry > vwap
        bear = any(b in breakouts for b in ("ORB_BEAR_BREAKDOWN", "PDL_BREAKDOWN")) and entry < vwap
        if not bull and not bear:
            return None

        direction = "BULLISH" if bull else "BEARISH"
        vol_ok = rel_vol >= 1.35
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=vol_ok,
            confidence_score=74.0 if vol_ok else 44.0,
            entry_condition=f"ORB/PDH-PDL Breakout + VWAP(₹{vwap}) alignment + RelVol={rel_vol}x",
            entry_price=entry,
            invalidating_condition=f"Breakout failure back across VWAP (₹{vwap})",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=_htf_match(direction, ctx.htf_bias),
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, self.signal_series(ctx)),
        )


class AdxEma50HtfStructureStrategy(BaseStrategy):
    """10. ADX + EMA 50 + Higher-Timeframe Structure institutional trend continuation."""

    strategy_name = "ADX_EMA50_HTF_STRUCTURE"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["ema_50"]) & (df["adx_14"] >= 22.0) & (df["plus_di"] > df["minus_di"])
        bear = (df["close"] < df["ema_50"]) & (df["adx_14"] >= 22.0) & (df["minus_di"] > df["plus_di"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        direction = "BULLISH" if val > 0 else "BEARISH"
        htf_ok = _htf_match(direction, ctx.htf_bias)
        pa_dir = ctx.price_action.get("trend_direction", "NEUTRAL")
        confirmed = htf_ok and pa_dir == direction
        t = ctx.technical
        entry = float(t["close"])
        sl, t1, t2 = self._build_levels(direction, entry, float(t["atr_14"]))
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=confirmed,
            confidence_score=78.0 if confirmed else 49.0,
            entry_condition=f"ADX({t['adx_14']})>=22 + Price vs EMA50(₹{t['ema_50']}) + HTF({ctx.htf_bias}) alignment",
            entry_price=entry,
            invalidating_condition=f"Close beyond EMA50 (₹{t['ema_50']}) or HTF bias shift",
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=float(t["relative_volume"]) >= 1.0,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=self.evaluate_historical_performance(ctx.enriched_df, sigs),
        )
