"""Tests for NSE UDiFF Bhavcopy delivery % parsing, schema migration, idempotency, batch serving & beat schedule."""

from __future__ import annotations

import io
import sqlite3
import zipfile
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd

from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.workers.scan_schedule import build_beat_schedule

IST = ZoneInfo("Asia/Kolkata")


def _make_udiff_zip(rows_csv: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("BhavCopy_NSE_CM_0_0_0_20261215_F_0000.csv", rows_csv)
    return buf.getvalue()


def test_schema_migration_adds_delivery_columns(tmp_path):
    db_path = tmp_path / "legacy_bhavcopy.sqlite"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE synced_dates (trade_date TEXT PRIMARY KEY, row_count INTEGER NOT NULL DEFAULT 0, synced_at TEXT NOT NULL);
            CREATE TABLE eod_bars (
                symbol TEXT NOT NULL, trade_date TEXT NOT NULL,
                open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
                volume INTEGER NOT NULL, traded_value REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (symbol, trade_date)
            );
            INSERT INTO eod_bars (symbol, trade_date, open, high, low, close, volume, traded_value)
            VALUES ('RELIANCE', '2026-12-12', 1250.0, 1270.0, 1245.0, 1265.0, 5000000, 6325000000.0);
            """
        )

    store = NSEBhavcopyStore(db_path=db_path)
    with sqlite3.connect(str(db_path)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(eod_bars)").fetchall()}
    assert "deliv_qty" in cols
    assert "deliv_pct" in cols

    dfs = store.get_batch_dfs(["RELIANCE"])
    assert "RELIANCE" in dfs
    assert list(dfs["RELIANCE"].columns) == [
        "open", "high", "low", "close", "volume", "delivery_qty", "delivery_pct"
    ]
    assert float(dfs["RELIANCE"]["delivery_pct"].iloc[0]) == 0.0


def test_parse_mto_text_7col_and_6col():
    mto_7col = "\n".join(
        [
            "Security Wise Delivery Position - Compulsory Rolling Settlement",
            "10,MTO,15122026,1700601959,0003534",
            "20,1,RELIANCE,EQ,1000000,625000,62.50",
            "20,2,TCS,EQ,500000,310000,62.00",
            "20,3,0SCL27,YW,80,80,100.00",
        ]
    )
    parsed = NSEBhavcopyStore._parse_mto_text(mto_7col)
    assert parsed["RELIANCE"] == (625000, 62.50)
    assert parsed["TCS"] == (310000, 62.00)
    assert "0SCL27" not in parsed

    mto_6col = "20,INFY,EQ,800000,400000,50.00\n"
    parsed6 = NSEBhavcopyStore._parse_mto_text(mto_6col)
    assert parsed6["INFY"] == (400000, 50.00)


def test_download_single_day_and_idempotent_sync(tmp_path):
    padding = "\n".join(
        f"2026-12-15,BOND{i:03d},N1,100.0,101.0,99.0,100.5,1000,100500.0"
        for i in range(120)
    )
    csv_body = (
        "TradDt,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal\n"
        "2026-12-15,RELIANCE,EQ,1260.0,1280.0,1255.0,1275.0,6000000,7650000000.0\n"
        "2026-12-15,TCS,EQ,4100.0,4150.0,4090.0,4140.0,1200000,4968000000.0\n"
        + padding
        + "\n"
    )
    zip_bytes = _make_udiff_zip(csv_body)
    mto_bytes = (
        "Security Wise Delivery Position - Compulsory Rolling Settlement\n"
        "10,MTO,15122026,1700601959,0003534\n"
        "Trade Date <15-DEC-2026>,Settlement Type <N>\n"
        "Record Type,Sr No,Name of Security,Quantity Traded,Deliverable Quantity,Delivery Pct\n"
        "20,1,RELIANCE,EQ,6000000,3600000,60.00\n"
        "20,2,TCS,EQ,1200000,780000,65.00\n"
    ).encode("utf-8")

    def _fake_get(url, timeout=15):
        resp = MagicMock()
        if "BhavCopy" in url:
            resp.status_code = 200
            resp.content = zip_bytes
        else:
            resp.status_code = 200
            resp.content = mto_bytes
        return resp

    mock_client = MagicMock()
    mock_client.get.side_effect = _fake_get

    iso_dt, rows = NSEBhavcopyStore._download_single_day(mock_client, "20261215")
    assert iso_dt == "2026-12-15"
    assert rows is not None and len(rows) == 2
    by_sym = {r[0]: r for r in rows}
    assert by_sym["RELIANCE"][8:] == (3600000, 60.0)
    assert by_sym["TCS"][8:] == (780000, 65.0)

    store = NSEBhavcopyStore(db_path=tmp_path / "sync_idem.sqlite")
    with patch.object(NSEBhavcopyStore, "_download_single_day", side_effect=lambda c, d, a=None: (f"{d[:4]}-{d[4:6]}-{d[6:8]}", rows)):
        s1 = store.sync_recent_days(calendar_days=5, max_workers=2)
        assert s1["newly_synced_days"] >= 1
        s2 = store.sync_recent_days(calendar_days=5, max_workers=2)
        assert s2["newly_synced_days"] == 0


def test_fetch_batch_ohlcv_serves_from_bhavcopy(tmp_path):
    store = NSEBhavcopyStore(db_path=tmp_path / "batch_bhav.sqlite")
    today_iso = datetime.now(IST).date().isoformat()
    dates = pd.bdate_range(end=today_iso, periods=35).strftime("%Y-%m-%d").tolist()
    bars = []
    synced = []
    for d in dates:
        bars.append(("RELIANCE", d, 1250.0, 1270.0, 1245.0, 1265.0, 5000000, 6325000000.0, 3000000, 60.0))
        bars.append(("TCS", d, 4100.0, 4140.0, 4085.0, 4125.0, 1100000, 4537500000.0, 715000, 65.0))
        synced.append((d, 2, f"{today_iso}T18:15:00+05:30"))
    with store._connect() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO eod_bars (symbol, trade_date, open, high, low, close, volume, traded_value, deliv_qty, deliv_pct) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            bars,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO synced_dates (trade_date, row_count, synced_at) VALUES (?, ?, ?)",
            synced,
        )
        conn.commit()

    from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider

    eng = IndianStockDataEngine(bhavcopy_store=store)
    closed_ist = datetime(2026, 12, 16, 20, 30, tzinfo=IST)
    with patch("app.engines.data_ingestion.indian_stock_data.NSETradingCalendar.get_session_status", return_value="CLOSED"), patch.object(
        eng, "_active_batch_provider", return_value=YFinanceFallbackProvider()
    ):
        reports = eng.fetch_batch_ohlcv(
            [("RELIANCE", "NSE"), ("TCS", "NSE")],
            timeframe="1d",
            period="6mo",
            min_bars=25,
        )
    assert reports[("RELIANCE", "NSE")].passed is True
    assert reports[("RELIANCE", "NSE")].source_provider == "nse_bhavcopy_udiff"
    assert "delivery_pct" in reports[("RELIANCE", "NSE")].cleaned_df.columns
    assert float(reports[("RELIANCE", "NSE")].cleaned_df["delivery_pct"].iloc[-1]) == 60.0
    assert reports[("TCS", "NSE")].source_provider == "nse_bhavcopy_udiff"
    _ = closed_ist


def test_beat_schedule_includes_daily_bhavcopy_sync():
    sched = build_beat_schedule()
    assert "bhavcopy-sync-daily" in sched
    entry = sched["bhavcopy-sync-daily"]
    assert entry["task"] == "app.workers.tasks.scheduled_bhavcopy_sync"
    assert entry["schedule"].hour == {18}
    assert entry["schedule"].minute == {15}
