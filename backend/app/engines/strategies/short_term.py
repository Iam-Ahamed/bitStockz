"""Short-Term Engine (2-7 trading days): Highest-priority 2-3% validated opportunity modules."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup


def _htf_ok(direction: str, htf_bias: str) -> bool:
    return htf_bias == "NEUTRAL" or htf_bias == direction


class ShortTermOpportunityEvaluator:
    """Validates 2-7 day ~2-3% upside opportunities without selecting unvalidated 3% targets."""

    @staticmethod
    def evaluate(
        ctx: StrategyContext,
        direction: str,
        entry: float,
        sl: float,
        t1: float,
        hist_perf: Dict[str, Any],
    ) -> Dict[str, Any]:
        settings = get_settings()
        df = ctx.enriched_df
        avg_daily_val_cr = (
            float((df["close"].tail(20) * df["volume"].tail(20)).mean()) / 1e7
            if len(df) >= 5
            else 0.0
        )
        liquidity_ok = avg_daily_val_cr >= 2.0 or float(df["volume"].tail(20).mean()) >= 50_000

        risk = max(abs(entry - sl), 1e-6)
        reward = abs(t1 - entry)
        potential_ret_pct = (reward / max(entry, 1.0)) * 100.0
        sl_dist_pct = (risk / max(entry, 1.0)) * 100.0
        rr = reward / risk

        # Probability combines empirical historical win rate and calibrated ML Target-1 prob (when available)
        hist_wr = float(hist_perf.get("win_rate_pct", 0.0)) / 100.0 if hist_perf.get("trades", 0) >= 3 else 0.50
        if ctx.ml_prob_t1_before_sl is not None:
            prob_target = 0.55 * float(ctx.ml_prob_t1_before_sl) + 0.45 * hist_wr
        else:
            prob_target = hist_wr

        # Regime & event-risk validation.  UNUSUAL_MARKET_CONDITIONS is a caution regime,
        # not a veto: it raises the required R:R and cuts position size instead.
        adverse_regime = (
            direction == "BULLISH" and ctx.market_regime == "STRONG_BEARISH_TREND"
        ) or (
            direction == "BEARISH" and ctx.market_regime == "STRONG_BULLISH_TREND"
        )
        caution_regime = ctx.market_regime == "UNUSUAL_MARKET_CONDITIONS"
        # The probability hurdle is this setup's own breakeven win rate. A fixed 0.42 floor
        # vetoed every setup whose base rate sits below it, the same calibration bias the
        # ML veto used to carry. 0.42 stays as the fallback when no sample exists yet.
        be_pct = hist_perf.get("breakeven_win_rate_pct")
        prob_hurdle = (
            float(be_pct) / 100.0
            if be_pct is not None and int(hist_perf.get("trades", 0) or 0) >= 3
            else 0.42
        )
        # A measured edge that clears costs and profit factor outranks a model probability
        # that was trained on a different barrier pair. The arbitration ML stage still
        # judges the model with the label base rate as its hurdle.
        edge_ok = (
            int(hist_perf.get("trades", 0) or 0) >= 3
            and float(hist_perf.get("profit_factor", 0.0) or 0.0)
            >= float(settings.MIN_STRATEGY_PROFIT_FACTOR)
            and float(hist_perf.get("expectancy_pct", 0.0) or 0.0)
            > float(settings.MIN_STRATEGY_EXPECTANCY_PCT)
        )
        prob_ok = prob_target >= prob_hurdle or edge_ok
        min_rr = (
            max(1.5, float(settings.UNUSUAL_REGIME_MIN_RR)) if caution_regime else 1.5
        )
        has_event_risk = len(ctx.event_risk_flags) > 0

        validated = (
            rr >= min_rr
            and potential_ret_pct >= 1.8
            and sl_dist_pct <= 6.5
            and liquidity_ok
            and not adverse_regime
            and not has_event_risk
            and prob_ok
        )

        reasons: List[str] = []
        if rr < min_rr:
            reasons.append(f"R:R {rr:.2f} < {min_rr:.2f}")
        if not liquidity_ok:
            reasons.append(f"Low liquidity ({avg_daily_val_cr:.2f} Cr/day)")
        if adverse_regime:
            reasons.append(f"Adverse market regime ({ctx.market_regime})")
        if has_event_risk:
            reasons.append(f"Event risk ({', '.join(ctx.event_risk_flags)})")
        if not prob_ok:
            reasons.append(
                f"Low target probability ({prob_target:.1%} < {prob_hurdle:.1%} breakeven)"
            )

        return {
            "validated": validated,
            "probability_hurdle": round(prob_hurdle, 4),
            "potential_return_pct": round(potential_ret_pct, 2),
            "target_probability": round(prob_target, 4),
            "stop_loss_distance_pct": round(sl_dist_pct, 2),
            "risk_reward_ratio": round(rr, 2),
            "expected_holding_period": "2-7 trading days",
            "historical_setup_performance": hist_perf,
            "market_regime": ctx.market_regime,
            "sector_strength_pct": round(ctx.sector_momentum_pct, 2),
            "avg_daily_turnover_cr": round(avg_daily_val_cr, 2),
            "liquidity_adequate": liquidity_ok,
            "event_risk_flags": list(ctx.event_risk_flags),
            "validation_notes": "Validated 2-7D risk-adjusted setup." if validated else "; ".join(reasons),
        }


class _BaseShortTermStrategy(BaseStrategy):
    horizon = "short_term"
    holding_period = "2-7 trading days"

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
        # Targets must clear the R:R floor of the current regime. A fixed 1.8 target can
        # never pass the 2.0 unusual-regime floor, which blocked every short-term setup
        # in that regime before any gate was reached.
        required_rr = 1.5
        if ctx.market_regime == "UNUSUAL_MARKET_CONDITIONS":
            required_rr = max(required_rr, float(get_settings().UNUSUAL_REGIME_MIN_RR))
        target_rr = max(1.8, required_rr)
        sl, t1, t2 = self._build_levels(
            direction,
            entry,
            float(t["atr_14"]),
            ctx.price_action.get("nearest_support"),
            ctx.price_action.get("nearest_resistance"),
            atr_mult=1.8,
            rr_t1=target_rr,
            rr_t2=max(2.8, target_rr + 1.0),
        )
        # Align Target 1 toward 2-3% short-term objective while strictly preserving R:R >= 1.6 and ordering t1 < t2 (or > for short)
        risk_d = max(abs(entry - sl), entry * 0.003)
        if direction == "BULLISH":
            candidate_t1 = max(t1, round(entry * 1.022, 2))
            if (candidate_t1 - entry) / risk_d >= 1.6:
                t1 = min(candidate_t1, round(entry * 1.035, 2)) if (t1 - entry) / entry < 0.035 else t1
            t2 = max(t2, round(t1 * 1.012, 2))
        else:
            candidate_t1 = min(t1, round(entry * 0.978, 2))
            if (entry - candidate_t1) / risk_d >= 1.6:
                t1 = max(candidate_t1, round(entry * 0.965, 2)) if (entry - t1) / entry < 0.035 else t1
            t2 = min(t2, round(t1 * 0.988, 2))

        hist_perf = self.evaluate_historical_performance(ctx.enriched_df, sigs, holding_bars=5)
        st_eval = ShortTermOpportunityEvaluator.evaluate(ctx, direction, entry, sl, t1, hist_perf)
        exp_ret, rr, sl_dist = self._risk_metrics(entry, sl, t1)
        vol_ok = float(t["relative_volume"]) >= 1.1
        htf_ok = _htf_ok(direction, ctx.htf_bias)
        final_confirmed = confirmed and bool(st_eval["validated"])

        conf = min(
            95.0,
            base_conf
            + (8.0 if vol_ok else 0.0)
            + (10.0 if htf_ok else 0.0)
            + (5.0 if st_eval["validated"] else -18.0),
        )
        return StrategySetup(
            strategy_name=self.strategy_name,
            detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
            timeframe=ctx.timeframe,
            direction=direction,
            confirmed=final_confirmed,
            confidence_score=max(15.0, conf),
            entry_condition=entry_cond,
            entry_price=entry,
            invalidating_condition=inval_cond,
            stop_loss_reference=sl,
            target_reference=t1,
            target_2_reference=t2,
            volume_confirmation=vol_ok,
            higher_timeframe_confirmation=htf_ok,
            historical_performance=hist_perf,
            horizon=self.horizon,
            expected_holding_period=self.holding_period,
            expected_return_pct=exp_ret,
            risk_reward_ratio=rr,
            stop_loss_distance_pct=sl_dist,
            target_probability=st_eval["target_probability"],
            short_term_evaluation=st_eval,
        )


class DailyBosRetestStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_DAILY_BOS_RETEST"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi20 = df["high"].shift(2).rolling(20, min_periods=5).max()
        lo20 = df["low"].shift(2).rolling(20, min_periods=5).min()
        bull = (df["close"].shift(1) > hi20) & (df["low"] <= hi20 * 1.006) & (df["close"] > hi20)
        bear = (df["close"].shift(1) < lo20) & (df["high"] >= lo20 * 0.994) & (df["close"] < lo20)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        retest = ctx.price_action.get("breakout_and_retest")
        events = ctx.price_action.get("structure_events", [])
        has_bos = any(e.get("type") == "BOS" for e in events)
        if not has_bos and not retest:
            return None
        if retest:
            d = "BULLISH" if "BULLISH" in str(retest.get("direction")) else "BEARISH"
            return self._finalize(ctx, d, self.signal_series(ctx), f"Daily BOS + Retest at ₹{retest['level']}", f"Close beyond retest level ₹{retest['level']}", 74.0)
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Daily BOS + structural retest ({d})", "Broken swing level failed", 71.0)


class DailyFvgOrderBlockStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_DAILY_FVG_ORDER_BLOCK"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["low"] > df["high"].shift(2)) & (df["close"] > df["ema_20"])
        bear = (df["high"] < df["low"].shift(2)) & (df["close"] < df["ema_20"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bull_ob = ctx.smc.get("active_bullish_ob")
        bear_ob = ctx.smc.get("active_bearish_ob")
        if bull_ob and ctx.smc.get("unfilled_bullish_fvg_count", 0) > 0:
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), f"Daily Bullish Order Block ({bull_ob['zone_low']}-{bull_ob['zone_high']}) + FVG", f"Close below OB ₹{bull_ob['zone_low']}", 73.0)
        if bear_ob and ctx.smc.get("unfilled_bearish_fvg_count", 0) > 0:
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), f"Daily Bearish Order Block ({bear_ob['zone_low']}-{bear_ob['zone_high']}) + FVG", f"Close above OB ₹{bear_ob['zone_high']}", 73.0)
        return None


class Ema20PullbackShortTermStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_EMA20_PULLBACK"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["ema_20"] > df["ema_50"]) & (df["low"] <= df["ema_20"] * 1.008) & (df["close"] > df["ema_20"]) & (df["close"] > df["open"])
        bear = (df["ema_20"] < df["ema_50"]) & (df["high"] >= df["ema_20"] * 0.992) & (df["close"] < df["ema_20"]) & (df["close"] < df["open"])
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Daily EMA20(₹{ctx.technical['ema_20']}) pullback continuation", f"Close beyond EMA50 ₹{ctx.technical['ema_50']}", 70.0)


class RsiBullishDivergenceShortTermStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_RSI_DIVERGENCE"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        p_low = df["low"] <= df["low"].rolling(14, min_periods=5).min().shift(1)
        rsi_hi = df["rsi_14"] > df["rsi_14"].rolling(14, min_periods=5).min().shift(1) + 2.5
        bull = p_low & rsi_hi & (df["rsi_14"] < 55)
        p_hi = df["high"] >= df["high"].rolling(14, min_periods=5).max().shift(1)
        rsi_lo = df["rsi_14"] < df["rsi_14"].rolling(14, min_periods=5).max().shift(1) - 2.5
        bear = p_hi & rsi_lo & (df["rsi_14"] > 45)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        recent = sigs.tail(3)
        val = int(recent[recent != 0].iloc[-1]) if (recent != 0).any() else 0
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"14-bar RSI {d.lower()} divergence at RSI={ctx.technical['rsi_14']}", "Divergence pivot low/high breached", 69.0)


class RelativeStrengthBreakoutShortTermStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_RELATIVE_STRENGTH_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["rs_vs_nifty_roc_10"] >= 1.5) & (df["close"] > df["high"].shift(1).rolling(15, min_periods=5).max())
        bear = (df["rs_vs_nifty_roc_10"] <= -1.5) & (df["close"] < df["low"].shift(1).rolling(15, min_periods=5).min())
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"RS vs NIFTY ({ctx.technical['rs_vs_nifty_roc_10']:+.2f}%) + 15D breakout", "RS ratio turns negative or breakout fails", 74.0)


class TwentyDayHighBreakoutStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_20D_HIGH_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        hi20 = df["high"].shift(1).rolling(20, min_periods=5).max()
        lo20 = df["low"].shift(1).rolling(20, min_periods=5).min()
        bull = (df["close"] > hi20) & (df["close"].shift(1) <= hi20)
        bear = (df["close"] < lo20) & (df["close"].shift(1) >= lo20)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        bks = ctx.price_action.get("breakouts", [])
        if "20D_HIGH_BREAKOUT" in bks:
            return self._finalize(ctx, "BULLISH", self.signal_series(ctx), "20-Day High breakout on daily close", "Close back below 20-day breakout pivot", 72.0)
        if "20D_LOW_BREAKDOWN" in bks:
            return self._finalize(ctx, "BEARISH", self.signal_series(ctx), "20-Day Low breakdown on daily close", "Close back above 20-day low pivot", 72.0)
        return None


class VolumeExpansionBreakoutStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_VOLUME_EXPANSION_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["relative_volume"] >= 1.5) & (df["close"] > df["open"]) & (df["close"] > df["donchian_upper_20"].shift(1) * 0.99)
        bear = (df["relative_volume"] >= 1.5) & (df["close"] < df["open"]) & (df["close"] < df["donchian_lower_20"].shift(1) * 1.01)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Daily volume expansion ({ctx.technical['relative_volume']}x) breakout", "Expansion bar low/high breached", 73.0)


class MultiTimeframeSmcStrategy(_BaseShortTermStrategy):
    strategy_name = "ST_MULTI_TIMEFRAME_SMC"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["close"] > df["ema_20"]) & (df["low"] > df["high"].shift(2))
        bear = (df["close"] < df["ema_20"]) & (df["high"] < df["low"].shift(2))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        smc_score = float(ctx.smc.get("smc_score", 0.0))
        if abs(smc_score) < 20.0:
            return None
        d = "BULLISH" if smc_score > 0 else "BEARISH"
        if not _htf_ok(d, ctx.htf_bias):
            return None
        return self._finalize(ctx, d, self.signal_series(ctx), f"MTF SMC confluence (score={smc_score:+.1f}, HTF={ctx.htf_bias})", "HTF structure or OB invalidation", 76.0)


class SupertrendEma50Strategy(_BaseShortTermStrategy):
    strategy_name = "ST_SUPERTREND_EMA50"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        bull = (df["supertrend_direction"] == 1) & (df["close"] > df["ema_50"]) & (df["adx_14"] >= 18.0)
        bear = (df["supertrend_direction"] == -1) & (df["close"] < df["ema_50"]) & (df["adx_14"] >= 18.0)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, f"Supertrend + EMA50(₹{ctx.technical['ema_50']}) aligned", f"Supertrend flip past ₹{ctx.technical['supertrend']}", 69.0)


class Nr7InsideBarBreakoutStrategy(_BaseShortTermStrategy):
    """NR7 (Narrowest Range of last 7 days) or Inside Bar breakout."""

    strategy_name = "ST_NR7_INSIDE_BAR_BREAKOUT"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        rng = df["high"] - df["low"]
        nr7_prev = rng.shift(1) <= rng.shift(1).rolling(7, min_periods=7).min()
        inside_prev = (df["high"].shift(1) <= df["high"].shift(2)) & (df["low"].shift(1) >= df["low"].shift(2))
        squeeze_prev = nr7_prev | inside_prev
        bull = squeeze_prev & (df["close"] > df["high"].shift(1))
        bear = squeeze_prev & (df["close"] < df["low"].shift(1))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        return self._finalize(ctx, d, sigs, "NR7 / Inside Bar volatility compression breakout", "Breakout bar midpoint failed", 72.0)


def _rsi(series: pd.Series, period: int = 2) -> pd.Series:
    """Wilder RSI on a price series (default period 2 for Connors-style mean reversion)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


class Rsi2MeanReversionStrategy(_BaseShortTermStrategy):
    """RSI(2) extreme mean reversion, restricted to range/low-volatility regimes."""

    strategy_name = "ST_RSI2_MEAN_REVERSION"

    _RANGE_REGIMES = ("SIDEWAYS_MARKET", "LOW_VOLATILITY_MARKET")

    def _regime_ok(self, ctx: StrategyContext) -> bool:
        return ctx.market_regime in self._RANGE_REGIMES or ctx.htf_bias == "NEUTRAL"

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        rsi2 = _rsi(df["close"], 2)
        above_200 = df["close"] > df["ema_200"] if "ema_200" in df.columns else pd.Series(True, index=df.index)
        below_200 = df["close"] < df["ema_200"] if "ema_200" in df.columns else pd.Series(False, index=df.index)
        bull = (rsi2 < 10.0) & above_200
        bear = (rsi2 > 90.0) & below_200
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        if not self._regime_ok(ctx):
            return None
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        rsi2_val = float(_rsi(ctx.enriched_df["close"], 2).iloc[-1])
        return self._finalize(
            ctx,
            d,
            sigs,
            f"RSI(2)={rsi2_val:.1f} extreme in {ctx.market_regime} regime",
            "RSI(2) normalised back inside 10-90 band",
            66.0,
        )


class DeliverySpikeStrategy(_BaseShortTermStrategy):
    """Delivery-percentage z-score spike confirming directional conviction (bhavcopy data)."""

    strategy_name = "ST_DELIVERY_SPIKE"

    def _delivery_z(self, df: pd.DataFrame) -> Optional[pd.Series]:
        if "delivery_pct" not in df.columns:
            return None
        dp = pd.to_numeric(df["delivery_pct"], errors="coerce")
        if dp.notna().sum() < 25:
            return None
        mu = dp.rolling(20, min_periods=10).mean()
        sd = dp.rolling(20, min_periods=10).std().replace(0.0, np.nan)
        return ((dp - mu) / sd).fillna(0.0)

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        z = self._delivery_z(df)
        if z is None:
            return pd.Series(0, index=df.index, dtype=int)
        up_day = df["close"] > df["open"]
        down_day = df["close"] < df["open"]
        bull = (z >= 1.5) & up_day & (df["close"] > df["close"].shift(1))
        bear = (z <= -1.5) & down_day & (df["close"] < df["close"].shift(1))
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        z = self._delivery_z(ctx.enriched_df)
        z_val = float(z.iloc[-1]) if z is not None else 0.0
        return self._finalize(
            ctx,
            d,
            sigs,
            f"Delivery % z-score {z_val:+.2f} with confirming price bar",
            "Delivery spike faded below 1.0 z-score",
            70.0,
        )


class GapFillStrategy(_BaseShortTermStrategy):
    """Overnight gap fade: gaps beyond ~1.2% tend to fill back toward the prior close."""

    strategy_name = "ST_GAP_FILL"

    _GAP_PCT = 1.2

    def signal_series(self, ctx: StrategyContext) -> pd.Series:
        df = ctx.enriched_df
        prev_close = df["close"].shift(1)
        gap_pct = ((df["open"] - prev_close) / prev_close.replace(0.0, np.nan)) * 100.0
        # Fade the gap while price has not yet retraced to the prior close.
        bull = (gap_pct <= -self._GAP_PCT) & (df["close"] < prev_close)
        bear = (gap_pct >= self._GAP_PCT) & (df["close"] > prev_close)
        return pd.Series(np.where(bull, 1, np.where(bear, -1, 0)), index=df.index)

    def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
        sigs = self.signal_series(ctx)
        val = int(sigs.iloc[-1])
        if val == 0:
            return None
        d = "BULLISH" if val > 0 else "BEARISH"
        df = ctx.enriched_df
        gap_pct = float((((df["open"].iloc[-1] - df["close"].iloc[-2]) / df["close"].iloc[-2]) * 100.0))
        return self._finalize(
            ctx,
            d,
            sigs,
            f"{gap_pct:+.2f}% overnight gap fading toward prior close",
            "Gap fully filled (price crossed prior close)",
            64.0,
        )


SHORT_TERM_STRATEGIES: List[BaseStrategy] = [
    DailyBosRetestStrategy(),
    DailyFvgOrderBlockStrategy(),
    Ema20PullbackShortTermStrategy(),
    RsiBullishDivergenceShortTermStrategy(),
    RelativeStrengthBreakoutShortTermStrategy(),
    TwentyDayHighBreakoutStrategy(),
    VolumeExpansionBreakoutStrategy(),
    MultiTimeframeSmcStrategy(),
    SupertrendEma50Strategy(),
    Nr7InsideBarBreakoutStrategy(),
    Rsi2MeanReversionStrategy(),
    DeliverySpikeStrategy(),
    GapFillStrategy(),
]
