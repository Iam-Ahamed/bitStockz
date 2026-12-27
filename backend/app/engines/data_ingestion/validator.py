"""Data Quality Engine: validation, anomaly detection, freshness checks & corporate actions."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class ValidationReport:
    """Comprehensive data quality & freshness report."""

    passed: bool
    cleaned_df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    dropped_rows: int = 0
    duplicate_rows_removed: int = 0
    missing_candles_estimated: int = 0
    abnormal_volume_bars: int = 0
    is_stale: bool = False
    stale_reason: Optional[str] = None
    data_age_seconds: Optional[float] = None
    allow_signal_generation: bool = True
    # Which provider served these bars and what freshness class it declares.
    # Batch scans carry per-symbol provenance here so the screener can label
    # delayed EOD data exactly like the single-symbol path does.
    source_provider: str = ""
    freshness_status: str = ""
    fetch_meta: Dict[str, Any] = field(default_factory=dict)


class MarketDataValidator:
    """Validates OHLCV bars, volume anomalies, missing bars, timezone & staleness."""

    REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")

    def __init__(self) -> None:
        self.settings = get_settings()

    def validate(
        self,
        df: pd.DataFrame,
        min_bars: int = 20,
        timeframe: str = "1d",
        now: Optional[datetime] = None,
        enforce_freshness: bool = False,
    ) -> ValidationReport:
        warnings: List[str] = []
        if df is None or df.empty:
            return ValidationReport(
                passed=False,
                cleaned_df=pd.DataFrame(columns=list(self.REQUIRED_COLUMNS)),
                warnings=["Empty OHLCV dataframe received."],
                is_stale=True,
                stale_reason="No market bars available.",
                allow_signal_generation=False,
            )

        work = df.copy()
        work.columns = [str(c).lower() for c in work.columns]

        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in work.columns]
        if missing_cols:
            return ValidationReport(
                passed=False,
                cleaned_df=pd.DataFrame(columns=list(self.REQUIRED_COLUMNS)),
                warnings=[f"Missing required OHLCV columns: {missing_cols}"],
                is_stale=True,
                stale_reason="Incomplete OHLCV schema.",
                allow_signal_generation=False,
            )

        # Normalize timestamps to Asia/Kolkata (IST); treat tz-naive market timestamps as IST
        if not isinstance(work.index, pd.DatetimeIndex):
            work.index = pd.to_datetime(work.index, errors="coerce")
        if work.index.tz is None:
            work.index = work.index.tz_localize(IST, nonexistent="shift_forward", ambiguous="NaT")
        else:
            work.index = work.index.tz_convert(IST)

        initial_len = len(work)
        work = work[~work.index.isna()]
        work = work.sort_index()

        # Duplicate record prevention
        dup_count = int(work.index.duplicated(keep="last").sum())
        if dup_count > 0:
            work = work[~work.index.duplicated(keep="last")]
            warnings.append(f"Removed {dup_count} duplicate bar timestamps.")

        for col in ("open", "high", "low", "close"):
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0).astype("int64")

        work = work.dropna(subset=["open", "high", "low", "close"])
        work = work[(work["open"] > 0) & (work["high"] > 0) & (work["low"] > 0) & (work["close"] > 0)]

        # Invalid OHLC envelope detection
        inconsistent = (
            (work["high"] < work[["open", "close"]].max(axis=1))
            | (work["low"] > work[["open", "close"]].min(axis=1))
            | (work["high"] < work["low"])
            | (work["volume"] < 0)
        )
        if inconsistent.any():
            count = int(inconsistent.sum())
            warnings.append(f"Dropped {count} bars failing OHLC/volume integrity constraints.")
            work = work[~inconsistent]

        dropped_rows = initial_len - len(work)
        if len(work) < min_bars:
            warnings.append(f"Insufficient validated bars: {len(work)} < {min_bars} required.")
            return ValidationReport(
                passed=False,
                cleaned_df=work,
                warnings=warnings,
                dropped_rows=dropped_rows,
                duplicate_rows_removed=dup_count,
                is_stale=True,
                stale_reason="Insufficient bars after validation.",
                allow_signal_generation=False,
            )

        # Abnormal volume spike detection (> 12x rolling 20-bar median)
        abnormal_vol = 0
        vol_series = work["volume"].astype(float)
        rolling_med = vol_series.rolling(window=20, min_periods=5).median().replace(0.0, np.nan)
        spike_mask = (vol_series > 12.0 * rolling_med).fillna(False)
        abnormal_vol = int(spike_mask.sum())
        if abnormal_vol > 0:
            warnings.append(f"Detected {abnormal_vol} abnormal volume spike bar(s) (>12x 20-bar median).")

        # Missing candle gap estimation
        missing_candles = self._estimate_missing_candles(work.index, timeframe)
        if missing_candles > 0:
            warnings.append(f"Detected approximately {missing_candles} missing bar gap(s) in '{timeframe}' series.")

        # Session-aware staleness detection
        ref_now = (now or datetime.now(tz=IST)).astimezone(IST)
        is_stale, stale_reason, age_sec = self._check_staleness(work.index[-1], timeframe, ref_now)
        if is_stale and stale_reason:
            warnings.append(f"Stale data detected: {stale_reason}")

        allow_signal = True
        if enforce_freshness and is_stale:
            allow_signal = False

        return ValidationReport(
            passed=True,
            cleaned_df=work,
            warnings=warnings,
            dropped_rows=dropped_rows,
            duplicate_rows_removed=dup_count,
            missing_candles_estimated=missing_candles,
            abnormal_volume_bars=abnormal_vol,
            is_stale=is_stale,
            stale_reason=stale_reason,
            data_age_seconds=age_sec,
            allow_signal_generation=allow_signal,
        )

    @staticmethod
    def _estimate_missing_candles(index: pd.DatetimeIndex, timeframe: str) -> int:
        if len(index) < 5:
            return 0
        if timeframe == "1d":
            # Compare expected NSE trading days vs observed days in recent 30-day tail
            tail_idx = index[-25:]
            expected = NSETradingCalendar.count_trading_days_between(
                tail_idx[0].date(), tail_idx[-1].date()
            )
            return max(0, expected - len(tail_idx))

        tf_mins = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60}.get(timeframe)
        if not tf_mins:
            return 0

        missing = 0
        for i in range(1, len(index)):
            prev_ts = index[i - 1]
            curr_ts = index[i]
            if prev_ts.date() == curr_ts.date():
                gap_mins = (curr_ts - prev_ts).total_seconds() / 60.0
                if gap_mins > tf_mins * 1.5:
                    missing += int(round(gap_mins / tf_mins)) - 1
        return missing

    def _check_staleness(
        self, latest_bar_ts: pd.Timestamp, timeframe: str, now_ist: datetime
    ) -> tuple[bool, Optional[str], float]:
        latest_ist = latest_bar_ts.tz_convert(IST).to_pydatetime()
        age_seconds = max(0.0, (now_ist - latest_ist).total_seconds())
        session = NSETradingCalendar.get_session_status(now_ist)

        if timeframe in ("1d", "1wk"):
            last_completed = NSETradingCalendar.last_completed_trading_day(now_ist)
            bar_date = latest_ist.date()
            lag_days = NSETradingCalendar.count_trading_days_between(bar_date, last_completed) - 1
            if timeframe == "1d" and lag_days > 1:
                return (
                    True,
                    f"Daily series lags last completed NSE session ({last_completed}) by {lag_days} trading days.",
                    round(age_seconds, 1),
                )
            if timeframe == "1wk" and lag_days > 6:
                return (
                    True,
                    f"Weekly series lags last completed NSE session ({last_completed}) by {lag_days} trading days.",
                    round(age_seconds, 1),
                )
            return False, None, round(age_seconds, 1)

        # Intraday staleness flags during live session or when latest intraday bar predates last session open
        if session == "OPEN_LIVE" and age_seconds > self.settings.STALE_INTRADAY_THRESHOLD_SECONDS:
            return (
                True,
                f"Latest {timeframe} bar is {int(age_seconds)}s old during live NSE session.",
                round(age_seconds, 1),
            )
        last_completed = NSETradingCalendar.last_completed_trading_day(now_ist)
        if latest_ist.date() < last_completed and session in ("PRE_OPEN", "AFTER_HOURS"):
            return (
                True,
                f"Latest {timeframe} intraday bar ({latest_ist.date()}) lags last NSE session ({last_completed}).",
                round(age_seconds, 1),
            )
        return False, None, round(age_seconds, 1)

    @staticmethod
    def apply_corporate_actions(
        df: pd.DataFrame,
        actions: List[Dict[str, object]],
    ) -> pd.DataFrame:
        """Backward-adjust OHLC and volume prior to split/bonus ex-dates."""
        if df is None or df.empty or not actions:
            return df
        work = df.copy()
        for act in sorted(actions, key=lambda x: str(x["ex_date"]), reverse=True):
            action_type = str(act.get("action_type", "")).upper()
            ex_date = pd.Timestamp(str(act["ex_date"])).date()
            num = float(act.get("ratio_numerator", 1.0))
            den = float(act.get("ratio_denominator", 1.0))
            if action_type in ("SPLIT", "BONUS") and num > 0 and den > 0:
                # Example: 1:5 split -> num=5, den=1 -> pre-ex price / 5, volume * 5
                factor = den / num
                mask = work.index.date < ex_date
                for col in ("open", "high", "low", "close"):
                    if col in work.columns:
                        work.loc[mask, col] = work.loc[mask, col] * factor
                if "volume" in work.columns:
                    work.loc[mask, "volume"] = (work.loc[mask, "volume"] / factor).round().astype("int64")
        return work

    @staticmethod
    def detect_unadjusted_jumps(
        df: pd.DataFrame,
        threshold_pct: float = 38.0,
    ) -> List[str]:
        """Detect extreme overnight close-to-close jumps indicative of unadjusted splits/bonuses."""
        if df is None or len(df) < 2 or "close" not in df.columns:
            return []
        closes = pd.to_numeric(df["close"], errors="coerce").dropna()
        if len(closes) < 2:
            return []
        pct_chg = closes.pct_change().abs() * 100.0
        flagged = closes.index[pct_chg >= threshold_pct]
        return [str(ts.date()) if hasattr(ts, "date") else str(ts)[:10] for ts in flagged]

    @staticmethod
    def separate_adjusted_and_executable(
        raw_df: pd.DataFrame,
        adj_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Return DataFrame with corporate-action-adjusted analysis OHLCV and unadjusted executable OHLC.

        ``open, high, low, close, volume`` hold the corporate-action-adjusted series for
        indicator/signal computation; ``exec_open, exec_high, exec_low, exec_close`` hold
        the split-unadjusted historical prices for realistic trade execution & sizing.
        """
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()
        base = raw_df.copy()
        base.columns = [str(c).lower() for c in base.columns]
        splits = (
            pd.to_numeric(base["stock splits"], errors="coerce").fillna(0.0)
            if "stock splits" in base.columns
            else pd.Series(0.0, index=base.index)
        )
        dividends = (
            pd.to_numeric(base["dividends"], errors="coerce").fillna(0.0)
            if "dividends" in base.columns
            else pd.Series(0.0, index=base.index)
        )

        # Reconstruct split-unadjusted executable prices from split-adjusted raw OHLC
        # by multiplying bars strictly prior to each split ex-date by the split ratio.
        exec_open = pd.to_numeric(base["open"], errors="coerce").copy()
        exec_high = pd.to_numeric(base["high"], errors="coerce").copy()
        exec_low = pd.to_numeric(base["low"], errors="coerce").copy()
        exec_close = pd.to_numeric(base["close"], errors="coerce").copy()

        split_events = splits[splits > 0]
        for ex_ts, ratio in split_events.items():
            if ratio > 0 and ratio != 1.0:
                prior_mask = base.index < ex_ts
                exec_open.loc[prior_mask] *= float(ratio)
                exec_high.loc[prior_mask] *= float(ratio)
                exec_low.loc[prior_mask] *= float(ratio)
                exec_close.loc[prior_mask] *= float(ratio)

        if adj_df is not None and not adj_df.empty:
            adj = adj_df.copy()
            adj.columns = [str(c).lower() for c in adj.columns]
            adj = adj.reindex(base.index)
            out = pd.DataFrame(
                {
                    "open": pd.to_numeric(adj["open"], errors="coerce").fillna(base["open"]),
                    "high": pd.to_numeric(adj["high"], errors="coerce").fillna(base["high"]),
                    "low": pd.to_numeric(adj["low"], errors="coerce").fillna(base["low"]),
                    "close": pd.to_numeric(adj["close"], errors="coerce").fillna(base["close"]),
                    "volume": pd.to_numeric(base["volume"], errors="coerce").fillna(0).astype("int64"),
                    "exec_open": exec_open,
                    "exec_high": exec_high,
                    "exec_low": exec_low,
                    "exec_close": exec_close,
                    "split_factor": splits,
                    "dividend": dividends,
                },
                index=base.index,
            )
        else:
            out = pd.DataFrame(
                {
                    "open": pd.to_numeric(base["open"], errors="coerce"),
                    "high": pd.to_numeric(base["high"], errors="coerce"),
                    "low": pd.to_numeric(base["low"], errors="coerce"),
                    "close": pd.to_numeric(base["close"], errors="coerce"),
                    "volume": pd.to_numeric(base["volume"], errors="coerce").fillna(0).astype("int64"),
                    "exec_open": exec_open,
                    "exec_high": exec_high,
                    "exec_low": exec_low,
                    "exec_close": exec_close,
                    "split_factor": splits,
                    "dividend": dividends,
                },
                index=base.index,
            )
        return out

    def assess_instrument_quality(
        self,
        symbol: str,
        df: pd.DataFrame,
        exchange: str = "NSE",
        data_source: str = "yfinance",
        corporate_action_status: str = "SPLIT_AND_DIVIDEND_ADJUSTED",
        corporate_actions_count: int = 0,
        min_bars: int = 250,
        is_index: bool = False,
    ) -> Dict[str, Any]:
        """Validate daily OHLCV history and return a structured per-instrument quality record."""
        report = self.validate(df, min_bars=min_bars, timeframe="1d", enforce_freshness=False)
        cleaned = report.cleaned_df

        if cleaned.empty:
            return {
                "symbol": symbol,
                "exchange": exchange,
                "data_source": data_source,
                "first_date": None,
                "last_date": None,
                "observations": 0,
                "expected_sessions": 0,
                "missing_observations": 0,
                "duplicate_records": report.duplicate_rows_removed,
                "dropped_invalid_ohlc": report.dropped_rows,
                "abnormal_volume_bars": 0,
                "suspended_zero_vol_bars": 0,
                "corporate_action_status": corporate_action_status,
                "corporate_actions_count": corporate_actions_count,
                "unadjusted_jump_flags": [],
                "quality_status": "FAIL",
                "notes": "; ".join(report.warnings) if report.warnings else "Empty dataset",
            }

        first_dt = cleaned.index[0].date()
        last_dt = cleaned.index[-1].date()
        obs = int(len(cleaned))
        expected_sessions = int(NSETradingCalendar.count_trading_days_between(first_dt, last_dt))
        missing_obs = max(0, expected_sessions - obs)
        zero_vol = int((cleaned["volume"] == 0).sum()) if "volume" in cleaned.columns else 0
        jump_flags = self.detect_unadjusted_jumps(cleaned, threshold_pct=float(self.settings.CORPORATE_ACTION_UNADJUSTED_JUMP_PCT))

        notes = list(report.warnings)
        if not is_index and zero_vol > 0:
            notes.append(f"{zero_vol} zero-volume bar(s) (possible suspension/illiquidity)")
        if jump_flags:
            notes.append(f"{len(jump_flags)} >= {self.settings.CORPORATE_ACTION_UNADJUSTED_JUMP_PCT:.0f}% jump(s): {jump_flags[:3]}")

        if not report.passed or obs < min_bars:
            status = "FAIL"
        elif (
            jump_flags
            or missing_obs > max(15, int(0.03 * max(expected_sessions, 1)))
            or report.dropped_rows > 5
            or (not is_index and zero_vol > 10)
        ):
            status = "WARN"
        else:
            status = "PASS"

        return {
            "symbol": symbol,
            "exchange": exchange,
            "data_source": data_source,
            "first_date": first_dt.isoformat(),
            "last_date": last_dt.isoformat(),
            "observations": obs,
            "expected_sessions": expected_sessions,
            "missing_observations": missing_obs,
            "duplicate_records": int(report.duplicate_rows_removed),
            "dropped_invalid_ohlc": int(report.dropped_rows),
            "abnormal_volume_bars": int(report.abnormal_volume_bars),
            "suspended_zero_vol_bars": zero_vol,
            "corporate_action_status": corporate_action_status,
            "corporate_actions_count": int(corporate_actions_count),
            "unadjusted_jump_flags": jump_flags,
            "quality_status": status,
            "notes": "; ".join(notes),
        }
