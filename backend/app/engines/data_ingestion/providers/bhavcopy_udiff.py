"""Official NSE/BSE UDiFF EOD Bhavcopy & Delivery Position CSV/ZIP archive adapter."""

import csv
import io
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from app.core.config import get_settings
from app.engines.data_ingestion.providers.base import (
    FreshnessStatus,
    MarketDataProvider,
    ProviderCapabilities,
    ProviderFetchResult,
)

IST = ZoneInfo("Asia/Kolkata")


class UDiFFBhavcopyProvider(MarketDataProvider):
    """Parses locally staged or authorized CM-UDiFF Common Bhavcopy & MTO delivery files.

    Does NOT scrape nseindia.com HTML. Reads standardized SEBI-harmonized UDiFF CSV/ZIP
    archives placed in UDIFF_BHAVCOPY_DIR (e.g. BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip).
    Provides official OHLCV, traded_value, num_trades, ISIN, and delivery_qty / delivery_pct
    when paired with MTO (Security-wise Delivery Position) files.
    """

    def __init__(self, archive_dir: Optional[str] = None) -> None:
        settings = get_settings()
        self.archive_dir = Path(archive_dir or settings.UDIFF_BHAVCOPY_DIR) if (archive_dir or settings.UDIFF_BHAVCOPY_DIR) else None
        self._file_cache: Dict[str, tuple[float, pd.DataFrame]] = {}

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_name="udiff_bhavcopy",
            display_name="NSE/BSE UDiFF EOD Bhavcopy",
            supported_timeframes=("1d",),
            resampled_timeframes=("1wk",),
            max_days_per_request={"1d": 3650},
            historical_depth_notes="Official SEBI UDiFF Common Bhavcopy EOD archives (post-2024 format) + MTO delivery files.",
            rate_limit_per_sec=100.0,
            rate_limit_per_min=6000,
            market_depth_levels=0,
            supports_delivery_data=True,
            supports_open_interest=True,
            requires_credentials=False,
            freshness_class=FreshnessStatus.HISTORICAL_EOD,
            docs_reference="https://www.nseindia.com/all-reports",
        )

    def is_configured(self) -> bool:
        return self.archive_dir is not None and self.archive_dir.exists()

    @staticmethod
    def parse_udiff_csv_bytes(raw_bytes: bytes, is_zip: bool = False) -> pd.DataFrame:
        """Parse standardized UDiFF Common Bhavcopy CSV (or zipped CSV) into a normalized DataFrame."""
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    return pd.DataFrame()
                text = zf.read(csv_names[0]).decode("utf-8", errors="replace")
        else:
            text = raw_bytes.decode("utf-8", errors="replace")

        df = pd.read_csv(io.StringIO(text))
        col_map = {
            "TckrSymb": "symbol",
            "ISIN": "isin",
            "SctySrs": "series",
            "TradDt": "trad_dt",
            "OpnPric": "open",
            "HghPric": "high",
            "LwPric": "low",
            "ClsPric": "close",
            "TtlTradgVol": "volume",
            "TtlTrfVal": "traded_value",
            "TtlNbOfTxsExctd": "num_trades",
            "OpnIntrst": "open_interest",
        }
        present = {k: v for k, v in col_map.items() if k in df.columns}
        if not {"TckrSymb", "OpnPric", "HghPric", "LwPric", "ClsPric"}.issubset(df.columns):
            return pd.DataFrame()
        out = df[list(present.keys())].rename(columns=present)
        if "trad_dt" in out.columns:
            # UDiFF trade dates represent NSE/BSE IST market close (15:30 IST)
            ts = pd.to_datetime(out["trad_dt"], errors="coerce")
            out["timestamp"] = ts.dt.tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)
        return out

    @staticmethod
    def parse_delivery_mto_text(mto_text: str) -> Dict[str, Dict[str, float]]:
        """Parse NSE MTO security-wise deliverable quantity CSV lines."""
        delivery_map: Dict[str, Dict[str, float]] = {}
        reader = csv.reader(io.StringIO(mto_text))
        for row in reader:
            # NSE MTO record format: 20,SYMBOL,SERIES,TRADED_QTY,DELIVERABLE_QTY,DELIVERY_PCT
            if len(row) >= 6 and row[0].strip() == "20":
                sym = row[1].strip().upper()
                try:
                    deliv_qty = int(float(row[4]))
                    deliv_pct = float(row[5])
                    delivery_map[sym] = {"delivery_qty": deliv_qty, "delivery_pct": deliv_pct}
                except ValueError:
                    continue
        return delivery_map

    def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start_dt: datetime,
        end_dt: datetime,
        exchange: str = "NSE",
        instrument_token: Optional[str] = None,
    ) -> ProviderFetchResult:
        t0 = time.perf_counter()
        if not self.is_configured():
            return ProviderFetchResult(
                success=False,
                provider_name="udiff_bhavcopy",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="UDIFF_BHAVCOPY_DIR is not configured or does not exist.",
            )

        if timeframe != "1d":
            return ProviderFetchResult(
                success=False,
                provider_name="udiff_bhavcopy",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error="UDiFF Bhavcopy only supplies daily (1d) end-of-day exchange archives.",
            )

        clean_sym = symbol.strip().upper()
        frames: List[pd.DataFrame] = []
        if self.archive_dir is None:  # explicit check: asserts are stripped under python -O
            raise RuntimeError("UDiFF Bhavcopy archive directory is not configured.")

        # Load optional MTO delivery files keyed by date token if present
        mto_by_date: Dict[str, Dict[str, Dict[str, float]]] = {}
        for mto_path in sorted(self.archive_dir.glob("*MTO*")):
            if mto_path.is_file():
                digits = "".join(ch for ch in mto_path.stem if ch.isdigit())
                mto_by_date[digits[-8:] if len(digits) >= 8 else mto_path.stem] = self.parse_delivery_mto_text(
                    mto_path.read_text(encoding="utf-8", errors="replace")
                )

        for path in sorted(self.archive_dir.glob("*BhavCopy*")):
            is_zip = path.suffix.lower() == ".zip"
            if path.suffix.lower() not in (".csv", ".zip"):
                continue
            cache_key = str(path)
            mtime = path.stat().st_mtime
            cached = self._file_cache.get(cache_key)
            if cached and cached[0] == mtime:
                parsed = cached[1]
            else:
                parsed = self.parse_udiff_csv_bytes(path.read_bytes(), is_zip=is_zip)
                self._file_cache[cache_key] = (mtime, parsed)
            if parsed.empty or "symbol" not in parsed.columns:
                continue
            sub = parsed[parsed["symbol"].astype(str).str.upper() == clean_sym]
            if not sub.empty and "timestamp" in sub.columns:
                sub = sub.copy()
                digits = "".join(ch for ch in path.stem if ch.isdigit())
                date_key = digits[-8:] if len(digits) >= 8 else ""
                if date_key in mto_by_date and clean_sym in mto_by_date[date_key]:
                    deliv = mto_by_date[date_key][clean_sym]
                    sub["delivery_qty"] = deliv["delivery_qty"]
                    sub["delivery_pct"] = deliv["delivery_pct"]
                frames.append(sub)

        if not frames:
            return ProviderFetchResult(
                success=False,
                provider_name="udiff_bhavcopy",
                freshness_status=FreshnessStatus.UNAVAILABLE,
                error=f"No staged UDiFF bhavcopy rows found for {clean_sym}.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        combined = pd.concat(frames)
        combined = combined.set_index("timestamp").sort_index()
        s_ts = pd.Timestamp(start_dt)
        e_ts = pd.Timestamp(end_dt)
        s_ts = s_ts.tz_localize(IST) if s_ts.tz is None else s_ts.tz_convert(IST)
        e_ts = e_ts.tz_localize(IST) if e_ts.tz is None else e_ts.tz_convert(IST)
        combined = combined[(combined.index >= s_ts) & (combined.index <= e_ts)]

        return ProviderFetchResult(
            success=not combined.empty,
            provider_name="udiff_bhavcopy",
            freshness_status=FreshnessStatus.HISTORICAL_EOD,
            df=combined,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
