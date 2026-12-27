"""Institutional Technical Indicator Engine (20+ vectorized indicators without lookahead)."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings


class TechnicalAnalysisEngine:
    """Computes trend, momentum, volatility, volume profile, pivots, Fib & RS indicators."""

    def compute_dataframe(
        self,
        df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Return a copy of OHLCV DataFrame enriched with all institutional indicators."""
        out = df.copy()
        close = out["close"].astype(float)
        high = out["high"].astype(float)
        low = out["low"].astype(float)
        volume = out["volume"].astype(float)
        vol_nonzero = volume.replace(0.0, np.nan)
        typical_price = (high + low + close) / 3.0

        # 1. Moving Averages (EMA 9/20/21/50/200, SMA 20/50/200)
        out["ema_9"] = close.ewm(span=9, adjust=False).mean()
        out["ema_20"] = close.ewm(span=20, adjust=False).mean()
        out["ema_21"] = close.ewm(span=21, adjust=False).mean()
        out["ema_50"] = close.ewm(span=50, adjust=False).mean()
        out["ema_200"] = close.ewm(span=200, adjust=False).mean()
        out["sma_20"] = close.rolling(window=20, min_periods=1).mean()
        out["sma_50"] = close.rolling(window=50, min_periods=1).mean()
        out["sma_200"] = close.rolling(window=200, min_periods=1).mean()

        # 2. RSI(14) & Stochastic RSI(14, 3, 3)
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        rsi_min = out["rsi_14"].rolling(window=14, min_periods=1).min()
        rsi_max = out["rsi_14"].rolling(window=14, min_periods=1).max()
        stoch_rsi_raw = ((out["rsi_14"] - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)).fillna(0.5) * 100.0
        out["stoch_rsi_k"] = stoch_rsi_raw.rolling(window=3, min_periods=1).mean()
        out["stoch_rsi_d"] = out["stoch_rsi_k"].rolling(window=3, min_periods=1).mean()

        # 3. MACD (12, 26, 9)
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        out["macd"] = ema_12 - ema_26
        out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
        out["macd_hist"] = out["macd"] - out["macd_signal"]

        # 4. ATR (14)
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        out["atr_14"] = tr.ewm(alpha=1 / 14, min_periods=1, adjust=False).mean()
        out["atr_pct"] = (out["atr_14"] / close.replace(0.0, np.nan)) * 100.0

        # 5. Supertrend (10, 3.0)
        atr_10 = tr.ewm(alpha=1 / 10, min_periods=1, adjust=False).mean()
        hl2 = (high + low) / 2.0
        basic_upper = (hl2 + 3.0 * atr_10).to_numpy()
        basic_lower = (hl2 - 3.0 * atr_10).to_numpy()
        c_arr = close.to_numpy()
        n = len(out)
        final_upper = basic_upper.copy()
        final_lower = basic_lower.copy()
        st_val = np.zeros(n)
        st_dir = np.ones(n, dtype=int)

        for i in range(1, n):
            final_upper[i] = (
                basic_upper[i]
                if basic_upper[i] < final_upper[i - 1] or c_arr[i - 1] > final_upper[i - 1]
                else final_upper[i - 1]
            )
            final_lower[i] = (
                basic_lower[i]
                if basic_lower[i] > final_lower[i - 1] or c_arr[i - 1] < final_lower[i - 1]
                else final_lower[i - 1]
            )
            if st_dir[i - 1] == 1:
                st_dir[i] = -1 if c_arr[i] < final_lower[i] else 1
            else:
                st_dir[i] = 1 if c_arr[i] > final_upper[i] else -1
            st_val[i] = final_lower[i] if st_dir[i] == 1 else final_upper[i]
        if n > 0:
            st_val[0] = final_lower[0]
        out["supertrend"] = st_val
        out["supertrend_direction"] = st_dir

        # 6. Bollinger Bands (20, 2) & Keltner Channels (20, 1.5) & Squeeze
        bb_mid = out["sma_20"]
        bb_std = close.rolling(window=20, min_periods=1).std(ddof=0).fillna(0.0)
        out["bb_upper"] = bb_mid + 2.0 * bb_std
        out["bb_lower"] = bb_mid - 2.0 * bb_std
        out["bb_width_pct"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0.0, np.nan)) * 100.0

        out["kc_mid"] = out["ema_20"]
        out["kc_upper"] = out["kc_mid"] + 1.5 * out["atr_14"]
        out["kc_lower"] = out["kc_mid"] - 1.5 * out["atr_14"]
        out["bollinger_squeeze"] = (out["bb_upper"] < out["kc_upper"]) & (out["bb_lower"] > out["kc_lower"])

        # 7. ADX & DMI (14)
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        atr_safe = out["atr_14"].replace(0.0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
        out["plus_di"] = plus_di.fillna(0.0)
        out["minus_di"] = minus_di.fillna(0.0)
        out["adx_14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

        # 8. Rolling VWAP & Strictly Causal Anchored VWAP (resets on trailing 30-bar swing low, no bfill)
        pv_20 = (typical_price * vol_nonzero.fillna(0.0)).rolling(window=20, min_periods=1).sum()
        v_20 = vol_nonzero.fillna(0.0).rolling(window=20, min_periods=1).sum().replace(0.0, np.nan)
        out["vwap"] = (pv_20 / v_20).fillna(typical_price)

        rolling_low_30 = low.rolling(window=30, min_periods=1).min().to_numpy()
        low_arr = low.to_numpy()
        tp_arr = typical_price.to_numpy()
        v_arr = volume.to_numpy()
        avwap = np.empty(n, dtype=float)
        cum_pv = 0.0
        cum_v = 0.0
        for i in range(n):
            if i == 0 or low_arr[i] <= rolling_low_30[i]:
                cum_pv = 0.0
                cum_v = 0.0
            cum_pv += tp_arr[i] * v_arr[i]
            cum_v += v_arr[i]
            avwap[i] = cum_pv / cum_v if cum_v > 0 else tp_arr[i]
        out["anchored_vwap"] = pd.Series(avwap, index=out.index)

        # 9. OBV, MFI(14), CMF(20), Relative Volume
        price_sign = np.sign(close.diff().fillna(0.0))
        out["obv"] = (price_sign * volume).cumsum()
        out["obv_ema_20"] = out["obv"].ewm(span=20, adjust=False).mean()

        raw_mf = typical_price * volume
        pos_mf = pd.Series(np.where(typical_price > typical_price.shift(1), raw_mf, 0.0), index=out.index)
        neg_mf = pd.Series(np.where(typical_price < typical_price.shift(1), raw_mf, 0.0), index=out.index)
        mfr = pos_mf.rolling(14, min_periods=1).sum() / neg_mf.rolling(14, min_periods=1).sum().replace(0.0, np.nan)
        out["mfi_14"] = (100.0 - (100.0 / (1.0 + mfr))).fillna(50.0)

        hl_span = (high - low).replace(0.0, np.nan)
        mfm = (((close - low) - (high - close)) / hl_span).fillna(0.0)
        mfv = mfm * volume
        out["cmf_20"] = (
            mfv.rolling(20, min_periods=1).sum()
            / volume.rolling(20, min_periods=1).sum().replace(0.0, np.nan)
        ).fillna(0.0)

        vol_sma20 = volume.rolling(window=20, min_periods=1).mean().replace(0.0, np.nan)
        out["relative_volume"] = (volume / vol_sma20).fillna(1.0)

        # 10. Donchian Channels (20 & 55)
        out["donchian_upper_20"] = high.rolling(20, min_periods=1).max()
        out["donchian_lower_20"] = low.rolling(20, min_periods=1).min()
        out["donchian_mid_20"] = (out["donchian_upper_20"] + out["donchian_lower_20"]) / 2.0
        out["donchian_upper_55"] = high.rolling(55, min_periods=1).max()
        out["donchian_lower_55"] = low.rolling(55, min_periods=1).min()
        out["donchian_mid_55"] = (out["donchian_upper_55"] + out["donchian_lower_55"]) / 2.0

        # 11. Relative Strength & Rolling Beta vs NIFTY (when benchmark DataFrame supplied)
        slope_bars = max(1, int(get_settings().ENTRY_HTF_EMA50_SLOPE_BARS))
        out["ema_50_slope_pct"] = (out["ema_50"].pct_change(slope_bars) * 100.0).fillna(0.0)
        out["sma_50_slope_pct"] = (out["sma_50"].pct_change(slope_bars) * 100.0).fillna(0.0)
        out["dist_ema20_atr"] = ((close - out["ema_20"]) / atr_safe).fillna(0.0)
        if benchmark_df is not None and not benchmark_df.empty and "close" in benchmark_df.columns:
            bench_aligned = benchmark_df["close"].reindex(out.index, method="ffill")
            rs_ratio = (close / bench_aligned.replace(0.0, np.nan)).ffill()
            out["rs_vs_nifty"] = rs_ratio
            out["rs_vs_nifty_roc_5"] = (rs_ratio.pct_change(5) * 100.0).fillna(0.0)
            out["rs_vs_nifty_roc_10"] = (rs_ratio.pct_change(10) * 100.0).fillna(0.0)
            out["rs_vs_nifty_roc_20"] = (rs_ratio.pct_change(20) * 100.0).fillna(0.0)
            out["nifty_ret_5"] = (bench_aligned.pct_change(5) * 100.0).fillna(0.0)
            out["nifty_ret_20"] = (bench_aligned.pct_change(20) * 100.0).fillna(0.0)
            bench_ema50 = bench_aligned.ewm(span=50, adjust=False).mean()
            out["nifty_above_ema50"] = (bench_aligned > bench_ema50).astype(float).fillna(0.5)
            stock_r1 = close.pct_change()
            bench_r1 = bench_aligned.pct_change()
            bench_var = bench_r1.rolling(60, min_periods=15).var(ddof=1).replace(0.0, np.nan)
            cov_sb = stock_r1.rolling(60, min_periods=15).cov(bench_r1)
            rolling_beta = (cov_sb / bench_var).clip(0.2, 2.5).fillna(1.0)
            out["beta_vs_nifty"] = rolling_beta
            stock_r10 = (close.pct_change(10) * 100.0).fillna(0.0)
            bench_r10 = (bench_aligned.pct_change(10) * 100.0).fillna(0.0)
            out["beta_adjusted_alpha_10_pct"] = stock_r10 - rolling_beta * bench_r10
        else:
            out["rs_vs_nifty"] = np.nan
            out["rs_vs_nifty_roc_5"] = 0.0
            out["rs_vs_nifty_roc_10"] = 0.0
            out["rs_vs_nifty_roc_20"] = 0.0
            out["nifty_ret_5"] = 0.0
            out["nifty_ret_20"] = 0.0
            out["nifty_above_ema50"] = 0.5
            out["beta_vs_nifty"] = 1.0
            out["beta_adjusted_alpha_10_pct"] = 0.0

        return out

    @staticmethod
    def compute_volume_profile(df: pd.DataFrame, lookback: int = 80, bins: int = 24) -> Dict[str, float]:
        """Compute POC, Value Area High (VAH), and Value Area Low (VAL) covering 70% volume."""
        win = df.tail(lookback)
        if win.empty:
            return {"vp_poc": 0.0, "vp_vah": 0.0, "vp_val": 0.0}
        lo = float(win["low"].min())
        hi = float(win["high"].max())
        if hi <= lo:
            return {"vp_poc": round(lo, 2), "vp_vah": round(hi, 2), "vp_val": round(lo, 2)}

        edges = np.linspace(lo, hi, bins + 1)
        hist = np.zeros(bins)
        tp = ((win["high"] + win["low"] + win["close"]) / 3.0).to_numpy(dtype=float)
        vols = win["volume"].to_numpy(dtype=float)
        indices = np.clip(np.digitize(tp, edges) - 1, 0, bins - 1)
        for idx, v in zip(indices, vols):
            hist[idx] += v

        poc_bin = int(np.argmax(hist))
        total_vol = float(np.sum(hist))
        poc_price = (edges[poc_bin] + edges[poc_bin + 1]) / 2.0

        # Expand out from POC until 70% of total volume is captured
        left = right = poc_bin
        acc = hist[poc_bin]
        target = 0.70 * total_vol
        while acc < target and (left > 0 or right < bins - 1):
            add_left = hist[left - 1] if left > 0 else -1.0
            add_right = hist[right + 1] if right < bins - 1 else -1.0
            if add_left >= add_right and left > 0:
                left -= 1
                acc += hist[left]
            elif right < bins - 1:
                right += 1
                acc += hist[right]
            else:
                break

        return {
            "vp_poc": round(float(poc_price), 2),
            "vp_vah": round(float(edges[right + 1]), 2),
            "vp_val": round(float(edges[left]), 2),
        }

    @staticmethod
    def compute_pivots_and_fib(df: pd.DataFrame) -> Dict[str, float]:
        """Compute Classic Floor Pivot Points from prior bar and Fibonacci levels from 50-bar range."""
        if len(df) < 2:
            return {}
        prev = df.iloc[-2]
        h, l, c = float(prev["high"]), float(prev["low"]), float(prev["close"])
        p = (h + l + c) / 3.0
        r1 = 2 * p - l
        s1 = 2 * p - h
        r2 = p + (h - l)
        s2 = p - (h - l)

        win = df.tail(50)
        rng_hi = float(win["high"].max())
        rng_lo = float(win["low"].min())
        span = rng_hi - rng_lo
        return {
            "pivot_p": round(p, 2),
            "pivot_r1": round(r1, 2),
            "pivot_r2": round(r2, 2),
            "pivot_s1": round(s1, 2),
            "pivot_s2": round(s2, 2),
            "fib_382": round(rng_hi - 0.382 * span, 2),
            "fib_500": round(rng_hi - 0.500 * span, 2),
            "fib_618": round(rng_hi - 0.618 * span, 2),
            "fib_786": round(rng_hi - 0.786 * span, 2),
        }

    def stage1_screen_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Cheap stage-1 ranking features (RSI, relative volume, ADX) without full enrichment.

        Matches the latest-bar values produced by :meth:`compute_dataframe` +
        :meth:`summarize` for the three fields the screener funnel ranks on, but skips the
        expensive supertrend loop, volume profile, pivots, beta and all unused indicators.
        For a 200-symbol universe this is the difference between ~30 s and ~1 s of CPU.
        """
        if df is None or df.empty:
            return {"rsi_14": 50.0, "relative_volume": 1.0, "adx_14": 15.0}
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)

        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi_series = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        vol_sma20 = volume.rolling(window=20, min_periods=1).mean().replace(0.0, np.nan)
        rel_vol_series = (volume / vol_sma20).fillna(1.0)

        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr_safe = tr.ewm(alpha=1 / 14, min_periods=1, adjust=False).mean().replace(0.0, np.nan)
        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
        adx_series = dx.ewm(alpha=1 / 14, adjust=False).mean()

        return {
            "rsi_14": round(float(rsi_series.iloc[-1]), 2),
            "relative_volume": round(float(rel_vol_series.iloc[-1]), 2),
            "adx_14": round(float(adx_series.iloc[-1]), 2),
        }

    def summarize(self, enriched_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract latest indicator snapshot and normalized [-100, +100] technical score."""
        latest = enriched_df.iloc[-1]
        close = float(latest["close"])
        ema_9 = float(latest["ema_9"])
        ema_20 = float(latest.get("ema_20", latest["ema_21"]))
        ema_21 = float(latest["ema_21"])
        ema_50 = float(latest["ema_50"])
        ema_200 = float(latest["ema_200"])
        rsi = float(latest["rsi_14"])
        stoch_k = float(latest.get("stoch_rsi_k", 50.0))
        macd_hist = float(latest["macd_hist"])
        adx = float(latest["adx_14"])
        plus_di = float(latest["plus_di"])
        minus_di = float(latest["minus_di"])
        vwap = float(latest["vwap"])
        avwap = float(latest.get("anchored_vwap", vwap))
        atr = float(latest["atr_14"])
        atr_pct = float(latest["atr_pct"])
        rel_vol = float(latest["relative_volume"])
        st_dir = int(latest.get("supertrend_direction", 1))
        mfi = float(latest.get("mfi_14", 50.0))
        cmf = float(latest.get("cmf_20", 0.0))
        squeeze = bool(latest.get("bollinger_squeeze", False))

        vp = self.compute_volume_profile(enriched_df)
        piv_fib = self.compute_pivots_and_fib(enriched_df)

        score = 0.0
        score += 15.0 if ema_9 > ema_20 else -15.0
        score += 15.0 if close > ema_50 else -15.0
        score += 12.0 if close > ema_200 else -12.0
        score += 15.0 if st_dir == 1 else -15.0

        if 52.0 <= rsi <= 68.0:
            score += 12.0
        elif 32.0 <= rsi <= 48.0:
            score -= 12.0
        elif rsi > 75.0:
            score -= 8.0
        elif rsi < 28.0:
            score += 8.0

        score += 12.0 if macd_hist > 0 else -12.0
        score += 10.0 if close > vwap else -10.0
        score += 6.0 if cmf > 0.05 else (-6.0 if cmf < -0.05 else 0.0)

        if adx > 22.0:
            score += 10.0 if plus_di > minus_di else -10.0

        score = float(np.clip(score, -100.0, 100.0))

        return {
            "close": round(close, 2),
            "ema_9": round(ema_9, 2),
            "ema_20": round(ema_20, 2),
            "ema_21": round(ema_21, 2),
            "ema_50": round(ema_50, 2),
            "ema_200": round(ema_200, 2),
            "sma_50": round(float(latest.get("sma_50", ema_50)), 2),
            "sma_200": round(float(latest.get("sma_200", ema_200)), 2),
            "rsi_14": round(rsi, 2),
            "stoch_rsi_k": round(stoch_k, 2),
            "macd_hist": round(macd_hist, 4),
            "adx_14": round(adx, 2),
            "plus_di": round(plus_di, 2),
            "minus_di": round(minus_di, 2),
            "atr_14": round(atr, 2),
            "atr_pct": round(atr_pct, 2),
            "supertrend": round(float(latest.get("supertrend", close)), 2),
            "supertrend_direction": st_dir,
            "vwap": round(vwap, 2),
            "anchored_vwap": round(avwap, 2),
            "relative_volume": round(rel_vol, 2),
            "mfi_14": round(mfi, 2),
            "cmf_20": round(cmf, 4),
            "obv": round(float(latest.get("obv", 0.0)), 2),
            "bb_upper": round(float(latest["bb_upper"]), 2),
            "bb_lower": round(float(latest["bb_lower"]), 2),
            "kc_upper": round(float(latest.get("kc_upper", latest["bb_upper"])), 2),
            "kc_lower": round(float(latest.get("kc_lower", latest["bb_lower"])), 2),
            "bollinger_squeeze": squeeze,
            "donchian_upper_20": round(float(latest.get("donchian_upper_20", close)), 2),
            "donchian_lower_20": round(float(latest.get("donchian_lower_20", close)), 2),
            "rs_vs_nifty_roc_10": round(float(latest.get("rs_vs_nifty_roc_10", 0.0)), 2),
            "ema_50_slope_pct": round(float(latest.get("ema_50_slope_pct", 0.0)), 3),
            "dist_ema20_atr": round(float(latest.get("dist_ema20_atr", 0.0)), 2),
            "beta_vs_nifty": round(float(latest.get("beta_vs_nifty", 1.0)), 2),
            "beta_adjusted_alpha_10_pct": round(float(latest.get("beta_adjusted_alpha_10_pct", 0.0)), 2),
            **vp,
            **piv_fib,
            "technical_score": round(score, 2),
        }
