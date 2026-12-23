"""Regression tests ensuring 1d OHLCV bars use one canonical midnight-IST timestamp per IST trading date."""

from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from app.models.market_data import dedup_ohlcv_rows, normalize_ohlcv_timestamp
from app.services.market_service import MarketService
from app.services.refresh_service import IncrementalRefreshService

IST = ZoneInfo("Asia/Kolkata")


def test_normalize_ohlcv_timestamp_1d_uses_midnight_ist() -> None:
    ts_close_ist = datetime(2026, 12, 22, 15, 30, tzinfo=IST)
    ts_close_utc = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    ts_midnight_ist = datetime(2026, 12, 22, 0, 0, tzinfo=IST)

    expected = datetime(2026, 12, 22, 0, 0, tzinfo=IST)
    assert normalize_ohlcv_timestamp(ts_close_ist, "1d") == expected
    assert normalize_ohlcv_timestamp(ts_close_utc, "1d") == expected
    assert normalize_ohlcv_timestamp(ts_midnight_ist, "1d") == expected

    # Intraday bars preserve their exact timestamp
    ts_15m = datetime(2026, 12, 22, 14, 45, tzinfo=IST)
    assert normalize_ohlcv_timestamp(ts_15m, "15m") == ts_15m


@pytest.mark.asyncio
async def test_refresh_and_market_services_write_one_1d_bar_per_ist_date(monkeypatch) -> None:
    captured_batches: list[list[dict]] = []

    class _FakeScalarRes:
        def scalar_one_or_none(self):
            return SimpleNamespace(id=1, yahoo_symbol="RELIANCE.NS")

    class _FakeDB:
        async def execute(self, stmt):
            # Capture pg_insert(OHLCVBar).values(rows) parameters
            if hasattr(stmt, "table") and getattr(stmt.table, "name", None) == "ohlcv_bars":
                params = stmt.compile().params
                # Extract rows from multi-row or single-row insert
                rows = []
                idx = 0
                while f"timestamp_m{idx}" in params or idx == 0:
                    suffix = f"_m{idx}" if f"timestamp_m{idx}" in params else ""
                    if f"timestamp{suffix}" not in params:
                        break
                    rows.append(
                        {
                            "instrument_id": params[f"instrument_id{suffix}"],
                            "timeframe": params[f"timeframe{suffix}"],
                            "timestamp": params[f"timestamp{suffix}"],
                        }
                    )
                    idx += 1
                    if suffix == "":
                        break
                captured_batches.append(rows)
            return _FakeScalarRes()

        async def commit(self):
            return None

        async def rollback(self):
            return None

    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-12-22 00:00:00+05:30"),
            pd.Timestamp("2026-12-22 15:30:00+05:30"),
        ]
    )
    df = pd.DataFrame(
        {
            "open": [1234.6, 1234.6],
            "high": [1237.5, 1237.5],
            "low": [1219.2, 1219.2],
            "close": [1235.0, 1235.0],
            "volume": [8660628, 8660628],
            "vwap": [1240.0, 1240.0],
        },
        index=idx,
    )

    db = _FakeDB()
    refresh_svc = IncrementalRefreshService()
    monkeypatch.setattr(refresh_svc.tech_engine, "compute_dataframe", lambda d: d)
    persisted = await refresh_svc._upsert_bars(db, "RELIANCE", "NSE", "1d", df, "upstox_v3")
    assert persisted == 1
    assert len(captured_batches[0]) == 1
    assert captured_batches[0][0]["timestamp"] == datetime(2026, 12, 22, 0, 0, tzinfo=IST)

    market_svc = MarketService()
    await market_svc._persist_bars(db, "RELIANCE", "NSE", "1d", df, "yfinance_delayed")
    assert len(captured_batches[1]) == 1
    assert captured_batches[1][0]["timestamp"] == datetime(2026, 12, 22, 0, 0, tzinfo=IST)


def test_dedup_ohlcv_rows_keeps_single_row_per_key() -> None:
    ts = datetime(2026, 12, 22, 0, 0, tzinfo=IST)
    rows = [
        {"instrument_id": 1, "timeframe": "1d", "timestamp": ts, "close": 100.0},
        {"instrument_id": 1, "timeframe": "1d", "timestamp": ts, "close": 101.0},
    ]
    deduped = dedup_ohlcv_rows(rows)
    assert len(deduped) == 1
    assert deduped[0]["close"] == 101.0


@pytest.mark.asyncio
async def test_upsert_bars_blocks_partial_or_adjusted_overwrite_of_full_unadjusted_bar(monkeypatch) -> None:
    import sqlite3
    from sqlalchemy.dialects import postgresql

    conn = sqlite3.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ohlcv_bars (
            instrument_id INTEGER NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL,
            vwap REAL,
            source_provider TEXT NOT NULL,
            is_adjusted INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (instrument_id, timeframe, timestamp)
        )
        """
    )

    class _FakeScalarRes:
        def scalar_one_or_none(self):
            return SimpleNamespace(id=1, yahoo_symbol="RELIANCE.NS")

    class _SqliteBackedDB:
        async def execute(self, stmt):
            if hasattr(stmt, "table") and getattr(stmt.table, "name", None) == "ohlcv_bars":
                compiled = stmt.compile(
                    dialect=postgresql.dialect(),
                    compile_kwargs={"literal_binds": True},
                )
                sql = str(compiled)
                assert "DO UPDATE SET" in sql
                assert "WHERE" in sql
                # Adapt PostgreSQL ILIKE / boolean literals for SQLite execution check
                import re

                sql_sqlite = (
                    sql.replace(" ILIKE ", " LIKE ")
                    .replace("false", "0")
                    .replace("true", "1")
                )
                sql_sqlite = re.sub(
                    r"%\(([^)]+)\)s",
                    lambda m: repr(compiled.params[m.group(1)]),
                    sql_sqlite,
                )
                conn.execute(sql_sqlite)
                conn.commit()
            return _FakeScalarRes()

        async def commit(self):
            conn.commit()

        async def rollback(self):
            conn.rollback()

    db = _SqliteBackedDB()
    svc = IncrementalRefreshService()
    monkeypatch.setattr(svc.tech_engine, "compute_dataframe", lambda d: d)

    def _df(close: float, vol: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "open": [close],
                "high": [close + 5.0],
                "low": [close - 5.0],
                "close": [close],
                "volume": [vol],
                "vwap": [close],
            },
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-22 15:30:00+05:30")]),
        )

    # 1. Seed a full, unadjusted EOD bar
    await svc._upsert_bars(db, "RELIANCE", "NSE", "1d", _df(1244.0, 15_000_000), "upstox_v3")
    row = conn.execute("SELECT close, volume, source_provider, is_adjusted FROM ohlcv_bars").fetchone()
    assert row == (1244.0, 15_000_000, "upstox_v3", 0)

    # 2. Adjusted bar (yfinance_delayed) must NOT overwrite full unadjusted bar
    await svc._upsert_bars(db, "RELIANCE", "NSE", "1d", _df(1230.0, 16_000_000), "yfinance_delayed")
    row = conn.execute("SELECT close, volume, source_provider, is_adjusted FROM ohlcv_bars").fetchone()
    assert row == (1244.0, 15_000_000, "upstox_v3", 0)

    # 3. Partial lower-volume unadjusted bar must NOT overwrite full unadjusted bar
    await svc._upsert_bars(db, "RELIANCE", "NSE", "1d", _df(1232.0, 2_000_000), "upstox_v3")
    row = conn.execute("SELECT close, volume, source_provider, is_adjusted FROM ohlcv_bars").fetchone()
    assert row == (1244.0, 15_000_000, "upstox_v3", 0)

    # 4. Full unadjusted bar CAN overwrite a previously adjusted bar
    conn.execute("DELETE FROM ohlcv_bars")
    await svc._upsert_bars(db, "RELIANCE", "NSE", "1d", _df(2242.0, 3_200_000), "yfinance_delayed")
    assert conn.execute("SELECT close, source_provider, is_adjusted FROM ohlcv_bars").fetchone() == (
        2242.0,
        "yfinance_delayed",
        1,
    )
    await svc._upsert_bars(db, "RELIANCE", "NSE", "1d", _df(2254.3, 3_200_000), "upstox_v3")
    assert conn.execute("SELECT close, source_provider, is_adjusted FROM ohlcv_bars").fetchone() == (
        2254.3,
        "upstox_v3",
        0,
    )
    conn.close()
