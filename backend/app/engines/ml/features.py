"""Anti-Leakage Feature Engineering Engine & Triple-Barrier Label Builder."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl

from app.core.config import get_settings
from app.engines.market_intelligence.fii_dii_store import FIIDIIFlowStore, get_shared_fii_dii_store
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector

FEATURE_SCHEMA_VERSION = "v2"

FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "overnight_gap_pct",
    "ema_9_20_spread",
    "ema_20_50_spread",
    "ema_50_200_spread",
    "dist_vwap_pct",
    "dist_support_20_pct",
    "dist_resistance_20_pct",
    "rsi_14",
    "macd_hist_norm",
    "adx_14",
    "atr_pct",
    "bb_pos",
    "rel_volume",
    "vol_zscore_20",
    "candle_body_pct",
    "causal_bos_flag",
    "causal_choch_flag",
    "causal_sweep_score",
    "causal_ob_proximity",
    "causal_fvg_imbalance",
    "delivery_pct_val",
    "rs_vs_nifty_roc_10",
    "realized_vol_20",
    "regime_code",
]

# Empirically pruned feature set (see docs/ml_diagnostics.md):
# drops the 5 noisy causal SMC columns (-0.020 OOS AUC) and 3 constant/duplicate
# context placeholders, and adds volatility-normalized returns, 52W positioning,
# wick rejection ratios, volatility expansion, and Kaufman trend efficiency.
CLEAN_FEATURE_SCHEMA_VERSION = "v2"

CLEAN_FEATURE_COLUMNS = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "overnight_gap_pct",
    "vol_adj_ret_5",
    "vol_adj_ret_20",
    "ema_9_20_spread",
    "ema_20_50_spread",
    "ema_50_200_spread",
    "dist_vwap_pct",
    "dist_support_20_pct",
    "dist_resistance_20_pct",
    "dist_52w_high_pct",
    "dist_52w_low_pct",
    "rsi_14",
    "macd_hist_norm",
    "adx_14",
    "atr_pct",
    "atr_ratio_5_20",
    "bb_pos",
    "rel_volume",
    "vol_zscore_20",
    "candle_body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "trend_efficiency_10",
    "delivery_pct_val",
    "delivery_pct",
    "delivery_pct_zscore_20d",
    "delivery_volume_ratio",
    "price_up_delivery_spike",
    "fii_net_zscore_5d",
    "fii_net_zscore_20d",
    "dii_net_zscore_5d",
    "dii_net_zscore_20d",
    "rel_ret_5d_vs_nifty",
    "rel_ret_20d_vs_sector",
    "cross_sectional_mom_rank",
    "rel_vol_rank",
    "rs_vs_nifty_roc_5",
    "rs_vs_nifty_roc_10",
    "rs_vs_nifty_roc_20",
    "beta_vs_nifty",
    "beta_adjusted_alpha_10_pct",
    "realized_vol_20",
    "regime_code",
]

# Public alias used by the pooled trainer and MLOps service.
CLEAN_FEATURE_COLUMNS = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "overnight_gap_pct",
    "vol_adj_ret_5",
    "vol_adj_ret_20",
    "ema_9_20_spread",
    "ema_20_50_spread",
    "ema_50_200_spread",
    "dist_vwap_pct",
    "dist_support_20_pct",
    "dist_resistance_20_pct",
    "dist_52w_high_pct",
    "dist_52w_low_pct",
    "rsi_14",
    "macd_hist_norm",
    "adx_14",
    "atr_pct",
    "atr_ratio_5_20",
    "bb_pos",
    "rel_volume",
    "vol_zscore_20",
    "candle_body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "trend_efficiency_10",
    "delivery_pct_val",
    "delivery_pct",
    "delivery_pct_zscore_20d",
    "delivery_volume_ratio",
    "price_up_delivery_spike",
    "fii_net_zscore_5d",
    "fii_net_zscore_20d",
    "dii_net_zscore_5d",
    "dii_net_zscore_20d",
    "rel_ret_5d_vs_nifty",
    "rel_ret_20d_vs_sector",
    "cross_sectional_mom_rank",
    "rel_vol_rank",
    "rs_vs_nifty_roc_5",
    "rs_vs_nifty_roc_10",
    "rs_vs_nifty_roc_20",
    "beta_vs_nifty",
    "beta_adjusted_alpha_10_pct",
    "realized_vol_20",
    "regime_code",
]

REGIME_CODE_MAP: Dict[str, float] = {
    "STRONG_BULLISH_TREND": 3.0,
    "WEAK_BULLISH_TREND": 2.0,
    "LOW_VOLATILITY_MARKET": 1.0,
    "SIDEWAYS_MARKET": 0.0,
    "WEAK_BEARISH_TREND": -1.0,
    "STRONG_BEARISH_TREND": -2.0,
    "HIGH_VOLATILITY_MARKET": -3.0,
    "UNUSUAL_MARKET_CONDITIONS": -4.0,
}


class FeatureEngineer:
    """Builds strictly causal point-in-time ML features and triple-barrier targets."""

    def __init__(self, fii_dii_store: Optional[FIIDIIFlowStore] = None) -> None:
        self.fii_dii_store = fii_dii_store

    def _get_fii_dii_store(self) -> Optional[FIIDIIFlowStore]:
        if self.fii_dii_store is not None:
            return self.fii_dii_store
        try:
            return get_shared_fii_dii_store()
        except Exception:
            return None

    @staticmethod
    def _is_intraday_frame(df: pd.DataFrame) -> bool:
        if len(df) < 2 or not isinstance(df.index, pd.DatetimeIndex):
            return False
        diffs = df.index.to_series().diff().dropna()
        if diffs.empty:
            return False
        return bool(diffs.median() < pd.Timedelta(hours=12))

    @staticmethod
    def enrich_cross_sectional_panel(
        panel_by_symbol: Dict[str, pd.DataFrame],
        sector_by_symbol: Optional[Dict[str, str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Compute causal date-by-date cross-sectional ranks and sector-relative returns.

        Each date ``t`` uses only information across symbols on date ``t`` (zero lookahead).
        Adds ``cross_sectional_mom_rank``, ``rel_vol_rank``, and ``rel_ret_20d_vs_sector``.
        """
        if not panel_by_symbol:
            return {}
        sec_map = sector_by_symbol or {}
        ret20_cols: Dict[str, pd.Series] = {}
        rvol_cols: Dict[str, pd.Series] = {}
        for sym, df in panel_by_symbol.items():
            if df is None or df.empty or "close" not in df.columns:
                continue
            c = pd.to_numeric(df["close"], errors="coerce")
            ret20_cols[sym] = ((c / c.shift(20)) - 1.0) * 100.0
            rv = (
                pd.to_numeric(df["relative_volume"], errors="coerce")
                if "relative_volume" in df.columns
                else pd.Series(1.0, index=df.index)
            )
            rvol_cols[sym] = rv

        if not ret20_cols:
            return dict(panel_by_symbol)

        ret20_mat = pd.DataFrame(ret20_cols)
        rvol_mat = pd.DataFrame(rvol_cols)
        mom_ranks = ret20_mat.rank(axis=1, pct=True).fillna(0.5)
        rvol_ranks = rvol_mat.rank(axis=1, pct=True).fillna(0.5)

        # Sector equal-weighted 20d return per date
        by_sector: Dict[str, List[str]] = {}
        for sym in ret20_mat.columns:
            sec = str(sec_map.get(sym) or "Unknown")
            by_sector.setdefault(sec, []).append(sym)
        sector_mean_ret20: Dict[str, pd.Series] = {}
        for sec, syms in by_sector.items():
            if len(syms) >= 2:
                sector_mean_ret20[sec] = ret20_mat[syms].mean(axis=1)
            else:
                sector_mean_ret20[sec] = ret20_mat.mean(axis=1)

        out: Dict[str, pd.DataFrame] = {}
        for sym, df in panel_by_symbol.items():
            if df is None or df.empty:
                continue
            copy_df = df.copy()
            if sym in mom_ranks.columns:
                copy_df["cross_sectional_mom_rank"] = mom_ranks[sym].reindex(copy_df.index).fillna(0.5).clip(0.0, 1.0)
            if sym in rvol_ranks.columns:
                copy_df["rel_vol_rank"] = rvol_ranks[sym].reindex(copy_df.index).fillna(0.5).clip(0.0, 1.0)
            sec = str(sec_map.get(sym) or "Unknown")
            if sym in ret20_mat.columns and sec in sector_mean_ret20:
                rel_sec = (ret20_mat[sym] - sector_mean_ret20[sec]).reindex(copy_df.index).fillna(0.0).clip(-50.0, 50.0)
                copy_df["rel_ret_20d_vs_sector"] = rel_sec
            out[sym] = copy_df
        return out

    @staticmethod
    def horizon_forward_bars(horizon: str) -> int:
        return {"scalping": 3, "intraday": 6, "short_term": 5, "swing": 15}.get(horizon, 5)

    @staticmethod
    def horizon_target_return(horizon: str) -> float:
        return {"scalping": 0.004, "intraday": 0.008, "short_term": 0.020, "swing": 0.045}.get(horizon, 0.020)

    @staticmethod
    def _compute_causal_smc_features(df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal (backward-only) BOS, CHoCH, Sweeps, OB proximity & FVG imbalance."""
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        prior_20_high = high.shift(1).rolling(20, min_periods=5).max()
        prior_20_low = low.shift(1).rolling(20, min_periods=5).min()
        prior_10_high = high.shift(1).rolling(10, min_periods=3).max()
        prior_10_low = low.shift(1).rolling(10, min_periods=3).min()

        bos_bull = (close > prior_20_high).astype(float)
        bos_bear = (close < prior_20_low).astype(float)
        causal_bos = bos_bull - bos_bear

        # Causal CHoCH: medium-term slope negative then break above 10-bar high (or vice versa)
        slope_15 = close.shift(1) - close.shift(16)
        choch_bull = ((slope_15 < 0) & (close > prior_10_high)).astype(float)
        choch_bear = ((slope_15 > 0) & (close < prior_10_low)).astype(float)
        causal_choch = choch_bull - choch_bear

        # Causal Liquidity Sweep: intraday wick pierces 10-bar extreme & closes back inside
        ssl_sweep = ((low < prior_10_low) & (close > prior_10_low)).astype(float)
        bsl_sweep = ((high > prior_10_high) & (close < prior_10_high)).astype(float)
        causal_sweep = ssl_sweep - bsl_sweep

        # Causal FVG rolling balance over past 10 bars
        bull_fvg = (low > high.shift(2)).astype(float)
        bear_fvg = (high < low.shift(2)).astype(float)
        fvg_imbalance = (bull_fvg - bear_fvg).rolling(10, min_periods=1).sum()

        # Causal OB proximity: distance to most recent bearish candle before strong up-bar
        avg_rng = (high - low).rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        bull_disp = ((close - open_) > 1.3 * avg_rng) & (close.shift(1) < open_.shift(1))
        ob_mid = pd.Series(np.where(bull_disp, (high.shift(1) + low.shift(1)) / 2.0, np.nan), index=df.index).ffill()
        ob_prox = ((close - ob_mid) / close.replace(0.0, np.nan)).fillna(0.0).clip(-0.15, 0.15)

        return pd.DataFrame(
            {
                "causal_bos_flag": causal_bos.fillna(0.0),
                "causal_choch_flag": causal_choch.fillna(0.0),
                "causal_sweep_score": causal_sweep.fillna(0.0),
                "causal_ob_proximity": ob_prox,
                "causal_fvg_imbalance": fvg_imbalance.fillna(0.0),
            },
            index=df.index,
        )

    def build_features(
        self,
        enriched_df: pd.DataFrame,
        context_meta: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Compute strictly causal features with zero future candle leakage."""
        meta = context_meta or {}
        df = enriched_df.copy()
        causal_smc = self._compute_causal_smc_features(df)

        # Ensure fallback if older dataframe lacks ema_20 or benchmark-relative columns
        if "ema_20" not in df.columns:
            df["ema_20"] = df["ema_21"]
        for bench_col, default_val in (
            ("rs_vs_nifty_roc_5", 0.0),
            ("rs_vs_nifty_roc_10", 0.0),
            ("rs_vs_nifty_roc_20", 0.0),
            ("nifty_ret_5", 0.0),
            ("nifty_ret_20", 0.0),
            ("nifty_above_ema50", 0.5),
            ("beta_vs_nifty", 1.0),
            ("beta_adjusted_alpha_10_pct", 0.0),
        ):
            if bench_col not in df.columns:
                df[bench_col] = default_val

        cols_needed = [
            "open", "high", "low", "close", "volume",
            "ema_9", "ema_20", "ema_50", "ema_200", "vwap",
            "rsi_14", "macd_hist", "adx_14", "atr_14", "atr_pct",
            "bb_upper", "bb_lower", "relative_volume",
            "rs_vs_nifty_roc_5", "rs_vs_nifty_roc_10", "rs_vs_nifty_roc_20",
            "nifty_ret_5", "nifty_ret_20", "nifty_above_ema50",
            "beta_vs_nifty", "beta_adjusted_alpha_10_pct",
        ]

        pl_df = pl.DataFrame(
            {col: df[col].to_numpy(dtype=np.float64) for col in cols_needed}
        )

        feat_pl = pl_df.with_columns(
            [
                ((pl.col("close") / pl.col("close").shift(1)) - 1.0).alias("ret_1"),
                ((pl.col("close") / pl.col("close").shift(2)) - 1.0).alias("ret_2"),
                ((pl.col("close") / pl.col("close").shift(3)) - 1.0).alias("ret_3"),
                ((pl.col("close") / pl.col("close").shift(5)) - 1.0).alias("ret_5"),
                ((pl.col("close") / pl.col("close").shift(10)) - 1.0).alias("ret_10"),
                ((pl.col("close") / pl.col("close").shift(20)) - 1.0).alias("ret_20"),
                ((pl.col("open") / pl.col("close").shift(1)) - 1.0).alias("overnight_gap_pct"),
                ((pl.col("ema_9") - pl.col("ema_20")) / pl.col("close")).alias("ema_9_20_spread"),
                ((pl.col("ema_20") - pl.col("ema_50")) / pl.col("close")).alias("ema_20_50_spread"),
                ((pl.col("ema_50") - pl.col("ema_200")) / pl.col("close")).alias("ema_50_200_spread"),
                ((pl.col("close") - pl.col("vwap")) / pl.col("close")).alias("dist_vwap_pct"),
                (pl.col("macd_hist") / pl.col("close")).alias("macd_hist_norm"),
                (
                    (pl.col("close") - pl.col("bb_lower"))
                    / (pl.col("bb_upper") - pl.col("bb_lower") + 1e-9)
                ).alias("bb_pos"),
                pl.col("relative_volume").alias("rel_volume"),
                ((pl.col("close") - pl.col("open")) / (pl.col("high") - pl.col("low") + 1e-9)).alias("candle_body_pct"),
                ((pl.col("high") - pl.max_horizontal("open", "close")) / (pl.col("high") - pl.col("low") + 1e-9)).alias("upper_wick_pct"),
                ((pl.min_horizontal("open", "close") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-9)).alias("lower_wick_pct"),
            ]
        )

        out = pd.DataFrame(
            {col: feat_pl[col].to_numpy() for col in feat_pl.columns},
            index=df.index,
        )

        # Volatility-normalized returns & volatility expansion ratio
        atr_frac = (df["atr_pct"].astype(float) / 100.0).replace(0.0, np.nan).fillna(0.015).clip(lower=0.002)
        out["vol_adj_ret_5"] = (out["ret_5"] / atr_frac).fillna(0.0).clip(-10.0, 10.0)
        out["vol_adj_ret_20"] = (out["ret_20"] / atr_frac).fillna(0.0).clip(-15.0, 15.0)
        vol_5 = out["ret_1"].rolling(5, min_periods=3).std(ddof=1)
        vol_20 = out["ret_1"].rolling(20, min_periods=5).std(ddof=1).replace(0.0, np.nan)
        out["atr_ratio_5_20"] = (vol_5 / vol_20).fillna(1.0).clip(0.2, 4.0)

        # 52-week (252-bar) high/low positioning (strictly backward-looking)
        high_252 = df["high"].rolling(252, min_periods=20).max()
        low_252 = df["low"].rolling(252, min_periods=20).min()
        out["dist_52w_high_pct"] = ((df["close"] - high_252) / df["close"]).fillna(0.0).clip(-0.9, 0.1)
        out["dist_52w_low_pct"] = ((df["close"] - low_252) / df["close"]).fillna(0.0).clip(-0.1, 2.0)

        # Kaufman Efficiency Ratio (10-bar): net move / total path length
        net_10 = (df["close"] - df["close"].shift(10)).abs()
        path_10 = df["close"].diff().abs().rolling(10, min_periods=5).sum().replace(0.0, np.nan)
        out["trend_efficiency_10"] = (net_10 / path_10).fillna(0.0).clip(0.0, 1.0)

        # Rolling S/R distance, volume z-score & realized vol (strictly backward-looking)
        sup_20 = df["low"].rolling(20, min_periods=5).min()
        res_20 = df["high"].rolling(20, min_periods=5).max()
        out["dist_support_20_pct"] = ((df["close"] - sup_20) / df["close"]).fillna(0.0)
        out["dist_resistance_20_pct"] = ((res_20 - df["close"]) / df["close"]).fillna(0.0)

        vol_mean = df["volume"].rolling(20, min_periods=5).mean()
        vol_std = df["volume"].rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan)
        out["vol_zscore_20"] = ((df["volume"] - vol_mean) / vol_std).fillna(0.0).clip(-5.0, 10.0)

        out["realized_vol_20"] = (
            out["ret_1"].rolling(20, min_periods=5).std(ddof=1) * np.sqrt(252) * 100.0
        ).fillna(0.0)

        for col in causal_smc.columns:
            out[col] = causal_smc[col]

        is_intraday = self._is_intraday_frame(df)

        # NSE Bhavcopy delivery features (1d only; graceful 0.0 fallback for intraday or missing MTO)
        if not is_intraday and "delivery_pct" in df.columns:
            dp = pd.to_numeric(df["delivery_pct"], errors="coerce").fillna(0.0).clip(0.0, 100.0)
            dp_mu = dp.rolling(20, min_periods=5).mean()
            dp_sd = dp.rolling(20, min_periods=5).std(ddof=1).replace(0.0, np.nan)
            dp_z = ((dp - dp_mu) / dp_sd).fillna(0.0).clip(-5.0, 5.0)
            if "delivery_qty" in df.columns:
                dq = pd.to_numeric(df["delivery_qty"], errors="coerce").fillna(0.0).clip(lower=0.0)
                vol_safe = pd.to_numeric(df["volume"], errors="coerce").replace(0.0, np.nan)
                d_ratio = (dq / vol_safe).fillna(dp / 100.0).clip(0.0, 1.0)
            else:
                d_ratio = (dp / 100.0).clip(0.0, 1.0)
            up_bar = (df["close"] > df["open"]) & (df["close"] > df["close"].shift(1))
            dn_bar = (df["close"] < df["open"]) & (df["close"] < df["close"].shift(1))
            spike_dir = np.where(up_bar & (dp_z >= 1.2), 1.0, np.where(dn_bar & (dp_z >= 1.2), -1.0, 0.0))

            out["delivery_pct_val"] = dp
            out["delivery_pct"] = dp
            out["delivery_pct_zscore_20d"] = dp_z
            out["delivery_volume_ratio"] = d_ratio
            out["price_up_delivery_spike"] = pd.Series(spike_dir, index=df.index, dtype=float)
        else:
            out["delivery_pct_val"] = 0.0
            out["delivery_pct"] = 0.0
            out["delivery_pct_zscore_20d"] = 0.0
            out["delivery_volume_ratio"] = 0.0
            out["price_up_delivery_spike"] = 0.0

        # NSE FII/DII lagged rolling 5d/20d flow z-scores (1-day lag -> zero lookahead)
        fii_store = None if is_intraday else self._get_fii_dii_store()
        if fii_store is not None and len(df) > 0:
            fii_df = fii_store.get_lagged_zscore_frame(df.index)
            for col in ("fii_net_zscore_5d", "fii_net_zscore_20d", "dii_net_zscore_5d", "dii_net_zscore_20d"):
                out[col] = fii_df[col].to_numpy(dtype=float)
        else:
            for col in ("fii_net_zscore_5d", "fii_net_zscore_20d", "dii_net_zscore_5d", "dii_net_zscore_20d"):
                out[col] = 0.0

        # Cross-sectional relative features (pre-computed by enrich_cross_sectional_panel or safe fallbacks)
        nifty_r5 = pd.to_numeric(df["nifty_ret_5"], errors="coerce").fillna(0.0) if "nifty_ret_5" in df.columns else 0.0
        out["rel_ret_5d_vs_nifty"] = ((out["ret_5"].fillna(0.0) * 100.0) - nifty_r5).clip(-40.0, 40.0)
        if "rel_ret_20d_vs_sector" in df.columns:
            out["rel_ret_20d_vs_sector"] = pd.to_numeric(df["rel_ret_20d_vs_sector"], errors="coerce").fillna(0.0).clip(-50.0, 50.0)
        elif "sector_momentum_pct" in meta:
            out["rel_ret_20d_vs_sector"] = ((out["ret_20"].fillna(0.0) * 100.0) - float(meta["sector_momentum_pct"])).clip(-50.0, 50.0)
        else:
            out["rel_ret_20d_vs_sector"] = 0.0
        out["cross_sectional_mom_rank"] = (
            pd.to_numeric(df["cross_sectional_mom_rank"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
            if "cross_sectional_mom_rank" in df.columns
            else 0.5
        )
        out["rel_vol_rank"] = (
            pd.to_numeric(df["rel_vol_rank"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
            if "rel_vol_rank" in df.columns
            else 0.5
        )

        # Unified causal 8-regime series on historical bars (including UNUSUAL_MARKET_CONDITIONS);
        # apply point-in-time live context_meta strictly to the final observation row when supplied.
        causal_regime_names = QuantitativeRegimeDetector.classify_causal_regime_series(df)
        causal_regime = causal_regime_names.map(REGIME_CODE_MAP).fillna(0.0).to_numpy(dtype=float)
        out["regime_code"] = pd.Series(causal_regime, index=df.index, dtype=float)
        if meta and len(out) > 0:
            last_idx = out.index[-1]
            if "regime_code" in meta:
                out.at[last_idx, "regime_code"] = float(meta["regime_code"])

        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def build_latest_sequence(
        self,
        enriched_df: pd.DataFrame,
        seq_len: int = 20,
        context_meta: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Return strictly latest (seq_len, n_features) window ending on the current bar."""
        feat_df = self.build_features(enriched_df, context_meta=context_meta)
        seq_df = feat_df[FEATURE_COLUMNS].ffill().fillna(0.0).tail(seq_len)
        return seq_df.to_numpy(dtype=np.float32)

    def prepare_supervised_dataset(
        self,
        enriched_df: pd.DataFrame,
        horizon: str,
        context_meta: Optional[Dict[str, float]] = None,
        feature_columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.DataFrame]:
        """Return (X, y_dir, y_t1_before_sl, y_fwd_ret, X_latest) with zero leakage."""
        cols = list(feature_columns or FEATURE_COLUMNS)
        feat_df = self.build_features(enriched_df, context_meta=context_meta)
        fwd_bars = self.horizon_forward_bars(horizon)
        target_ret = self.horizon_target_return(horizon)

        closes = feat_df["close"].to_numpy(dtype=float)
        highs = feat_df["high"].to_numpy(dtype=float)
        lows = feat_df["low"].to_numpy(dtype=float)
        atrs = feat_df["atr_14"].to_numpy(dtype=float)
        n = len(feat_df)

        settings = get_settings()
        tp_atr_mult = float(settings.ML_TRIPLE_BARRIER_TP_ATR_MULT)
        sl_atr_mult = float(settings.ML_TRIPLE_BARRIER_SL_ATR_MULT)

        y_dir = np.full(n, np.nan)
        y_t1_sl = np.full(n, np.nan)
        y_fwd_ret = np.full(n, np.nan)

        for i in range(n - fwd_bars):
            entry = closes[i]
            if entry <= 0:
                continue
            fut_close = closes[i + fwd_bars]
            fwd_r = (fut_close / entry) - 1.0
            y_fwd_ret[i] = fwd_r * 100.0

            # Aligned Triple-Barrier path check: 1.5x ATR profit target vs 1.2x ATR stop over holding_bars
            atr_safe = max(atrs[i], entry * 0.005)
            t1_price = entry + tp_atr_mult * atr_safe
            sl_price = entry - sl_atr_mult * atr_safe
            hit_t1_first = 0.0
            hit_sl_first = False
            for j in range(i + 1, i + fwd_bars + 1):
                if lows[j] <= sl_price:
                    hit_t1_first = 0.0
                    hit_sl_first = True
                    break
                if highs[j] >= t1_price:
                    hit_t1_first = 1.0
                    break
            y_t1_sl[i] = hit_t1_first
            y_dir[i] = 1.0 if (hit_t1_first == 1.0 or (not hit_sl_first and fwd_r >= target_ret * 0.5)) else 0.0

        feat_df["y_dir"] = y_dir
        feat_df["y_t1_sl"] = y_t1_sl
        feat_df["y_fwd_ret"] = y_fwd_ret

        X_latest = feat_df[cols].iloc[[-1]].ffill().fillna(0.0)
        labeled = feat_df.dropna(subset=cols + ["y_dir", "y_t1_sl", "y_fwd_ret"])

        return (
            labeled[cols],
            labeled["y_dir"].astype(int),
            labeled["y_t1_sl"].astype(int),
            labeled["y_fwd_ret"].astype(float),
            X_latest,
        )
