"""Fast Local SQLite Archive & Incremental Downloader for NSE UDiFF EOD Bhavcopy Archives."""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from app.core.logging import get_logger
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_BHAVCOPY_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "nse_bhavcopy.sqlite"

NSE_ARCHIVE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "*/*",
}


class NSEBhavcopyStore:
    """Stores official NSE UDiFF EQ EOD bars in local SQLite for sub-100ms multi-stock reads."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_BHAVCOPY_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS synced_dates (
                        trade_date TEXT PRIMARY KEY,
                        row_count INTEGER NOT NULL DEFAULT 0,
                        synced_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS eod_bars (
                        symbol TEXT NOT NULL,
                        trade_date TEXT NOT NULL,
                        open REAL NOT NULL,
                        high REAL NOT NULL,
                        low REAL NOT NULL,
                        close REAL NOT NULL,
                        volume INTEGER NOT NULL,
                        traded_value REAL NOT NULL DEFAULT 0.0,
                        PRIMARY KEY (symbol, trade_date)
                    );
                    CREATE INDEX IF NOT EXISTS idx_eod_bars_date ON eod_bars (trade_date);
                    """
                )

    def get_synced_summary(self) -> Dict[str, object]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), MAX(trade_date), MIN(trade_date) FROM synced_dates WHERE row_count > 0"
            ).fetchone()
            bar_count = conn.execute("SELECT COUNT(*) FROM eod_bars").fetchone()[0]
        return {
            "trading_days_synced": int(row[0] or 0),
            "latest_trade_date": row[1],
            "earliest_trade_date": row[2],
            "total_bars": int(bar_count or 0),
            "db_path": str(self.db_path),
        }

    def latest_synced_trade_date(self) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(trade_date) FROM synced_dates WHERE row_count > 0").fetchone()
            return row[0] if row and row[0] else None

    @staticmethod
    def _download_single_day(
        client: httpx.Client,
        date_str_compact: str,
        allowed_symbols: Optional[set[str]] = None,
    ) -> Tuple[str, Optional[List[tuple]]]:
        """Download and parse one day's NSE UDiFF CM Bhavcopy ZIP (returns YYYY-MM-DD, rows)."""
        iso_date = f"{date_str_compact[:4]}-{date_str_compact[4:6]}-{date_str_compact[6:8]}"
        url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date_str_compact}_F_0000.csv.zip"
        try:
            resp = client.get(url, timeout=15)
            if resp.status_code == 404 or len(resp.content) < 2000:
                return iso_date, []
            if resp.status_code != 200:
                return iso_date, None
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    return iso_date, []
                text = zf.read(csv_names[0]).decode("utf-8", errors="replace")

            rows: List[tuple] = []
            for r in csv.DictReader(io.StringIO(text)):
                if (r.get("SctySrs") or "").strip() != "EQ":
                    continue
                sym = (r.get("TckrSymb") or "").strip().upper()
                if not sym:
                    continue
                if allowed_symbols is not None and sym not in allowed_symbols:
                    continue
                try:
                    opn = float(r.get("OpnPric") or 0)
                    hi = float(r.get("HghPric") or 0)
                    lo = float(r.get("LwPric") or 0)
                    cls = float(r.get("ClsPric") or 0)
                    vol = int(float(r.get("TtlTradgVol") or 0))
                    tval = float(r.get("TtlTrfVal") or 0.0)
                except ValueError:
                    continue
                if cls <= 0 or opn <= 0:
                    continue
                td = (r.get("TradDt") or iso_date).strip()[:10]
                rows.append((sym, td, opn, hi, lo, cls, vol, tval))
            return iso_date, rows
        except Exception:
            return iso_date, None

    def sync_recent_days(
        self,
        calendar_days: int = 135,
        max_workers: int = 8,
        allowed_symbols: Optional[set[str]] = None,
    ) -> Dict[str, object]:
        """Download any missing NSE UDiFF Bhavcopy EOD archives within recent calendar window."""
        now_ist = datetime.now(tz=IST)
        with self._connect() as conn:
            already = {
                r[0]: r[1]
                for r in conn.execute("SELECT trade_date, row_count FROM synced_dates").fetchall()
            }

        pending_compact: List[str] = []
        for offset in range(0, calendar_days):
            d = now_ist.date() - timedelta(days=offset)
            # Skip non-trading days cleanly without extra HTTP traffic
            if not NSETradingCalendar.is_trading_day(d):
                continue
            # Do not permanently mark today empty before market close (16:15 IST)
            if d == now_ist.date() and (now_ist.hour < 16 or (now_ist.hour == 16 and now_ist.minute < 15)):
                continue
            iso_d = d.isoformat()
            if iso_d in already and (already[iso_d] > 0 or d < now_ist.date()):
                continue
            pending_compact.append(d.strftime("%Y%m%d"))

        if not pending_compact:
            summary = self.get_synced_summary()
            summary["newly_synced_days"] = 0
            return summary

        now_iso = now_ist.isoformat()
        downloaded_days = 0
        total_inserted = 0

        limits = httpx.Limits(max_connections=max_workers + 2, max_keepalive_connections=max_workers)
        with httpx.Client(headers=NSE_ARCHIVE_HEADERS, limits=limits, follow_redirects=True) as client:
            with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(pending_compact)))) as pool:
                futs = [
                    pool.submit(self._download_single_day, client, dt_compact, allowed_symbols)
                    for dt_compact in pending_compact
                ]
                batch_bars: List[tuple] = []
                batch_dates: List[tuple] = []
                for fut in as_completed(futs):
                    iso_date, rows = fut.result()
                    if rows is None:
                        continue
                    batch_dates.append((iso_date, len(rows), now_iso))
                    if rows:
                        downloaded_days += 1
                        total_inserted += len(rows)
                        batch_bars.extend(rows)

        if batch_dates:
            with self._write_lock:
                with self._connect() as conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO eod_bars (symbol, trade_date, open, high, low, close, volume, traded_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        batch_bars,
                    )
                    conn.executemany(
                        "INSERT OR REPLACE INTO synced_dates (trade_date, row_count, synced_at) VALUES (?, ?, ?)",
                        batch_dates,
                    )
                    conn.commit()

        summary = self.get_synced_summary()
        summary["newly_synced_days"] = downloaded_days
        summary["newly_inserted_bars"] = total_inserted
        return summary

    def get_batch_dfs(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Read multi-symbol EOD bars from SQLite in chunked IN-queries (<100ms for 1,300 stocks)."""
        clean_syms = list(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))
        if not clean_syms:
            return {}

        buckets: Dict[str, List[tuple]] = {s: [] for s in clean_syms}
        chunk_size = 450
        with self._connect() as conn:
            for i in range(0, len(clean_syms), chunk_size):
                chunk = clean_syms[i : i + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                params: List[object] = list(chunk)
                where = f"symbol IN ({placeholders})"
                if start_date:
                    where += " AND trade_date >= ?"
                    params.append(start_date[:10])
                if end_date:
                    where += " AND trade_date <= ?"
                    params.append(end_date[:10])
                sql = (
                    f"SELECT symbol, trade_date, open, high, low, close, volume "
                    f"FROM eod_bars WHERE {where} ORDER BY symbol, trade_date"
                )
                for sym, td, opn, hi, lo, cls, vol in conn.execute(sql, params):
                    buckets[sym].append((td, opn, hi, lo, cls, vol))

        out: Dict[str, pd.DataFrame] = {}
        ts_cache: Dict[str, pd.Timestamp] = {}
        for sym, rows in buckets.items():
            if not rows:
                continue
            dates_raw = [r[0] for r in rows]
            missing_dates = [d for d in dates_raw if d not in ts_cache]
            if missing_dates:
                parsed = pd.to_datetime(missing_dates)
                for raw_d, dt_obj in zip(missing_dates, parsed):
                    ts_cache[raw_d] = dt_obj.tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)
            idx = pd.DatetimeIndex([ts_cache[d] for d in dates_raw], name="timestamp")
            df = pd.DataFrame(
                [r[1:] for r in rows],
                columns=["open", "high", "low", "close", "volume"],
                index=idx,
            )
            out[sym] = df
        return out

    def get_latest_quotes(self) -> Dict[str, Dict[str, object]]:
        """Compute latest close, 1-day change_pct, and volume for all synced symbols for Redis hydration."""
        with self._connect() as conn:
            dates = [
                r[0]
                for r in conn.execute(
                    "SELECT trade_date FROM synced_dates WHERE row_count > 0 ORDER BY trade_date DESC LIMIT 2"
                ).fetchall()
            ]
            if not dates:
                return {}
            latest_dt = dates[0]
            prev_dt = dates[1] if len(dates) > 1 else None
            latest_rows = conn.execute(
                "SELECT symbol, close, volume FROM eod_bars WHERE trade_date = ?", (latest_dt,)
            ).fetchall()
            prev_map: Dict[str, float] = {}
            if prev_dt:
                prev_map = {
                    sym: float(cls)
                    for sym, cls in conn.execute(
                        "SELECT symbol, close FROM eod_bars WHERE trade_date = ?", (prev_dt,)
                    ).fetchall()
                }

        quotes: Dict[str, Dict[str, object]] = {}
        for sym, cls, vol in latest_rows:
            prev = prev_map.get(sym)
            chg = round(((float(cls) / prev) - 1.0) * 100.0, 2) if prev and prev > 0 else None
            quotes[sym] = {
                "last_price": round(float(cls), 2),
                "change_pct": chg,
                "volume": int(vol),
                "trade_date": latest_dt,
            }
        return quotes


_shared_bhavcopy_store: Optional[NSEBhavcopyStore] = None


def get_shared_bhavcopy_store() -> NSEBhavcopyStore:
    """Return process-wide NSEBhavcopyStore singleton."""
    global _shared_bhavcopy_store
    if _shared_bhavcopy_store is None:
        _shared_bhavcopy_store = NSEBhavcopyStore()
    return _shared_bhavcopy_store
