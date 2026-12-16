"""NSE FII/DII Daily Cash Net-Flow Store & Fetcher (SQLite-backed, Point-in-Time Causal)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_FII_DII_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "nse_fii_dii.sqlite"

NSE_API_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/reports/fii-dii",
}


class FIIDIIFlowStore:
    """Stores daily NSE FII/DII cash activity in SQLite and serves lagged rolling flow z-scores."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_FII_DII_DB_PATH)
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
                    CREATE TABLE IF NOT EXISTS fii_dii_flows (
                        trade_date TEXT PRIMARY KEY,
                        fii_buy_cr REAL NOT NULL DEFAULT 0.0,
                        fii_sell_cr REAL NOT NULL DEFAULT 0.0,
                        fii_net_cr REAL NOT NULL DEFAULT 0.0,
                        dii_buy_cr REAL NOT NULL DEFAULT 0.0,
                        dii_sell_cr REAL NOT NULL DEFAULT 0.0,
                        dii_net_cr REAL NOT NULL DEFAULT 0.0,
                        synced_at TEXT NOT NULL
                    );
                    """
                )

    def upsert_flows(self, rows: Sequence[Dict[str, object]]) -> int:
        """Insert or update daily FII/DII flow records (idempotent by ``trade_date``)."""
        if not rows:
            return 0
        now_iso = datetime.now(tz=IST).isoformat()
        payload = []
        for r in rows:
            td = str(r.get("trade_date") or "").strip()[:10]
            if not td:
                continue
            payload.append(
                (
                    td,
                    float(r.get("fii_buy_cr") or 0.0),
                    float(r.get("fii_sell_cr") or 0.0),
                    float(r.get("fii_net_cr") or 0.0),
                    float(r.get("dii_buy_cr") or 0.0),
                    float(r.get("dii_sell_cr") or 0.0),
                    float(r.get("dii_net_cr") or 0.0),
                    str(r.get("synced_at") or now_iso),
                )
            )
        if not payload:
            return 0
        with self._write_lock:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO fii_dii_flows (
                        trade_date, fii_buy_cr, fii_sell_cr, fii_net_cr,
                        dii_buy_cr, dii_sell_cr, dii_net_cr, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload,
                )
                conn.commit()
        return len(payload)

    def sync_latest(self, timeout: float = 10.0) -> Dict[str, object]:
        """Best-effort fetch of latest NSE FII/DII cash activity into SQLite."""
        try:
            with httpx.Client(headers=NSE_API_HEADERS, follow_redirects=True, timeout=timeout) as client:
                client.get("https://www.nseindia.com", timeout=timeout)
                resp = client.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=timeout)
                if resp.status_code != 200:
                    return {"synced": 0, "status": f"http_{resp.status_code}"}
                items = resp.json()
                if not isinstance(items, list):
                    return {"synced": 0, "status": "unexpected_payload"}

            by_date: Dict[str, Dict[str, float]] = {}
            for item in items:
                cat = str(item.get("category") or "").upper()
                raw_dt = str(item.get("date") or "").strip()
                if not raw_dt:
                    continue
                try:
                    iso_dt = pd.to_datetime(raw_dt).date().isoformat()
                except Exception:
                    continue
                bucket = by_date.setdefault(iso_dt, {})
                buy_v = float(str(item.get("buyValue") or "0").replace(",", ""))
                sell_v = float(str(item.get("sellValue") or "0").replace(",", ""))
                net_v = float(str(item.get("netValue") or "0").replace(",", ""))
                if "FII" in cat or "FPI" in cat:
                    bucket["fii_buy_cr"] = buy_v
                    bucket["fii_sell_cr"] = sell_v
                    bucket["fii_net_cr"] = net_v
                elif "DII" in cat:
                    bucket["dii_buy_cr"] = buy_v
                    bucket["dii_sell_cr"] = sell_v
                    bucket["dii_net_cr"] = net_v

            rows = [{"trade_date": dt, **vals} for dt, vals in by_date.items()]
            count = self.upsert_flows(rows)
            return {"synced": count, "status": "ok"}
        except Exception as exc:
            logger.debug("fii_dii_sync_skipped", error=str(exc))
            return {"synced": 0, "status": "unavailable", "error": str(exc)}

    def load_frame(self) -> pd.DataFrame:
        """Return chronologically sorted FII/DII flows indexed by YYYY-MM-DD string."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT trade_date, fii_net_cr, dii_net_cr FROM fii_dii_flows ORDER BY trade_date"
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["fii_net_cr", "dii_net_cr"])
        df = pd.DataFrame(rows, columns=["trade_date", "fii_net_cr", "dii_net_cr"]).set_index("trade_date")
        return df

    def get_lagged_zscore_frame(self, bar_dates: pd.Index) -> pd.DataFrame:
        """Align rolling 5d/20d FII & DII net-flow z-scores to ``bar_dates`` with a 1-day lag.

        NSE publishes EOD FII/DII data after market close (~19:30 IST). Lagging by 1 trading
        day ensures bar ``T`` (15:30 IST) only sees flows published on or before ``T - 1``.
        """
        empty = pd.DataFrame(
            {
                "fii_net_zscore_5d": np.zeros(len(bar_dates), dtype=float),
                "fii_net_zscore_20d": np.zeros(len(bar_dates), dtype=float),
                "dii_net_zscore_5d": np.zeros(len(bar_dates), dtype=float),
                "dii_net_zscore_20d": np.zeros(len(bar_dates), dtype=float),
            },
            index=bar_dates,
        )
        flows = self.load_frame()
        if flows.empty or len(bar_dates) == 0:
            return empty

        def _rolling_z(s: pd.Series, win: int, min_p: int) -> pd.Series:
            mu = s.rolling(win, min_periods=min_p).mean()
            sd = s.rolling(win, min_periods=min_p).std(ddof=1).replace(0.0, np.nan)
            return ((s - mu) / sd).fillna(0.0).clip(-5.0, 5.0)

        # Compute z-scores strictly on historical flow series, then lag by 1 trading day
        flow_feats = pd.DataFrame(
            {
                "fii_net_zscore_5d": _rolling_z(flows["fii_net_cr"], 5, 3).shift(1).fillna(0.0),
                "fii_net_zscore_20d": _rolling_z(flows["fii_net_cr"], 20, 5).shift(1).fillna(0.0),
                "dii_net_zscore_5d": _rolling_z(flows["dii_net_cr"], 5, 3).shift(1).fillna(0.0),
                "dii_net_zscore_20d": _rolling_z(flows["dii_net_cr"], 20, 5).shift(1).fillna(0.0),
            },
            index=flows.index,
        )

        # Map bar_dates (DatetimeIndex or string index) to YYYY-MM-DD and forward-fill from <= date
        dt_idx = pd.to_datetime(bar_dates, errors="coerce")
        date_strs = [d.strftime("%Y-%m-%d") if pd.notna(d) else "" for d in dt_idx]
        union_dates = sorted(set(flow_feats.index).union(d for d in date_strs if d))
        reindexed = flow_feats.reindex(union_dates).ffill().fillna(0.0)

        out = pd.DataFrame(index=bar_dates)
        for col in ("fii_net_zscore_5d", "fii_net_zscore_20d", "dii_net_zscore_5d", "dii_net_zscore_20d"):
            out[col] = [float(reindexed.at[d, col]) if d in reindexed.index else 0.0 for d in date_strs]
        return out


_shared_fii_dii_store: Optional[FIIDIIFlowStore] = None


def get_shared_fii_dii_store() -> FIIDIIFlowStore:
    """Return process-wide FIIDIIFlowStore singleton."""
    global _shared_fii_dii_store
    if _shared_fii_dii_store is None:
        _shared_fii_dii_store = FIIDIIFlowStore()
    return _shared_fii_dii_store
