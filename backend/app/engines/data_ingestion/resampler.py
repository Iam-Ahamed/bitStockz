"""Multi-Timeframe (MTF) Resampler generating higher-TF candles aligned to IST 09:15 open."""

from typing import Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")

SUPPORTED_TIMEFRAMES: tuple[str, ...] = ("1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk")

# Ordered minutes for validation of down-to-up aggregation
TF_MINUTES: Dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "1d": 1440,
    "1wk": 10080,
}


class MultiTimeframeResampler:
    """Aggregates validated lower-timeframe OHLCV bars into higher timeframes in IST."""

    @staticmethod
    def _ensure_ist_index(df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            work.index = pd.to_datetime(work.index)
        if work.index.tz is None:
            work.index = work.index.tz_localize(IST, nonexistent="shift_forward", ambiguous="NaT")
        else:
            work.index = work.index.tz_convert(IST)
        return work[~work.index.isna()].sort_index()

    def resample(self, df: pd.DataFrame, source_tf: str, target_tf: str) -> pd.DataFrame:
        """Resample OHLCV (+ optional OI/delivery/traded_value) from source_tf to target_tf."""
        if df is None or df.empty:
            return pd.DataFrame()
        if source_tf == target_tf:
            return self._ensure_ist_index(df)
        if TF_MINUTES.get(target_tf, 0) <= TF_MINUTES.get(source_tf, 0):
            raise ValueError(f"Cannot downsample or equal-resample {source_tf} -> {target_tf}")

        work = self._ensure_ist_index(df)

        agg_rules: Dict[str, str] = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
        if "open_interest" in work.columns:
            agg_rules["open_interest"] = "last"
        if "delivery_qty" in work.columns:
            agg_rules["delivery_qty"] = "sum"
        if "traded_value" in work.columns:
            agg_rules["traded_value"] = "sum"

        if target_tf in ("3m", "5m", "15m", "30m", "1h"):
            # Anchor intraday NSE bars to 09:15 IST (15-min offset from :00 hour boundary)
            freq_map = {
                "3m": "3min",
                "5m": "5min",
                "15m": "15min",
                "30m": "30min",
                "1h": "60min",
            }
            origin_dt = work.index[0].normalize() + pd.Timedelta(hours=9, minutes=15)
            resampled = work.resample(
                freq_map[target_tf],
                origin=origin_dt,
                label="left",
                closed="left",
            ).agg(agg_rules)
            # Filter to official NSE cash market window 09:15 - 15:30 IST
            mins = resampled.index.hour * 60 + resampled.index.minute
            resampled = resampled[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)]
        elif target_tf == "1d":
            resampled = work.resample("1D", label="left", closed="left").agg(agg_rules)
        elif target_tf == "1wk":
            resampled = work.resample("W-FRI", label="right", closed="right").agg(agg_rules)
            # Never emit a future-dated weekly timestamp beyond the latest observed bar
            max_ts = work.index.max()
            if not resampled.empty and max_ts is not pd.NaT:
                resampled.index = resampled.index.map(lambda ts: min(ts, max_ts))
        else:
            raise ValueError(f"Unsupported target timeframe: {target_tf}")

        resampled = resampled.dropna(subset=["open", "high", "low", "close"])
        if "delivery_qty" in resampled.columns and "volume" in resampled.columns:
            resampled["delivery_pct"] = (
                resampled["delivery_qty"] / resampled["volume"].replace(0, pd.NA)
            ) * 100.0
        return resampled

    def build_available_timeframes(
        self,
        base_bars_by_tf: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """Populate all 8 supported timeframes by aggregating from the highest-resolution base."""
        output: Dict[str, pd.DataFrame] = {}
        for tf in SUPPORTED_TIMEFRAMES:
            if tf in base_bars_by_tf and not base_bars_by_tf[tf].empty:
                output[tf] = self._ensure_ist_index(base_bars_by_tf[tf])

        # Derive missing intraday timeframes from 1m or 5m
        intraday_sources = [tf for tf in ("1m", "3m", "5m", "15m", "30m") if tf in output]
        if intraday_sources:
            finest = intraday_sources[0]
            for target_tf in ("3m", "5m", "15m", "30m", "1h"):
                if target_tf not in output and TF_MINUTES[target_tf] > TF_MINUTES[finest]:
                    derived = self.resample(output[finest], finest, target_tf)
                    if not derived.empty:
                        output[target_tf] = derived

        # Derive weekly from daily
        if "1wk" not in output and "1d" in output:
            weekly = self.resample(output["1d"], "1d", "1wk")
            if not weekly.empty:
                output["1wk"] = weekly

        return output
