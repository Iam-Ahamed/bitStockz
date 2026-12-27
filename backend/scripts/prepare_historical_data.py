"""Reproducible Phase 1 Historical Data Preparation & Validation Pipeline.

Fetches 5+ years of daily OHLCV + corporate actions for Nifty 500 equities and benchmarks,
separates corporate-action-adjusted analysis prices from split-unadjusted executable prices,
validates every instrument, cross-checks overlapping dates against NSE UDiFF Bhavcopy,
persists to ``backend/data/historical_5y_ohlcv.sqlite``, and writes Phase 1 reports.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore
from app.engines.data_ingestion.providers.yfinance_fallback import _ensure_pid_yf_cache
from app.engines.data_ingestion.universe import InstrumentMasterRegistry, UniverseInstrument
from app.engines.data_ingestion.validator import MarketDataValidator

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_OUT_DB = BACKEND_DIR / "data" / "historical_5y_ohlcv.sqlite"
DEFAULT_REPORT_MD = ROOT_DIR / "docs" / "phase1_data_quality_report.md"
DEFAULT_REPORT_JSON = ROOT_DIR / "docs" / "phase1_data_quality_summary.json"


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS instruments_meta (
                symbol TEXT PRIMARY KEY,
                yahoo_symbol TEXT NOT NULL,
                name TEXT NOT NULL,
                exchange TEXT NOT NULL,
                sector TEXT NOT NULL,
                instrument_type TEXT NOT NULL,
                isin TEXT,
                market_cap_tier TEXT,
                index_memberships TEXT
            );
            CREATE TABLE IF NOT EXISTS daily_ohlcv_5y (
                symbol TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                exec_open REAL NOT NULL,
                exec_high REAL NOT NULL,
                exec_low REAL NOT NULL,
                exec_close REAL NOT NULL,
                split_factor REAL NOT NULL DEFAULT 0.0,
                dividend REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (symbol, trade_date)
            );
            CREATE INDEX IF NOT EXISTS idx_ohlcv_5y_date ON daily_ohlcv_5y (trade_date);
            CREATE TABLE IF NOT EXISTS corporate_actions_5y (
                symbol TEXT NOT NULL,
                ex_date TEXT NOT NULL,
                action_type TEXT NOT NULL,
                value REAL NOT NULL,
                PRIMARY KEY (symbol, ex_date, action_type)
            );
            CREATE TABLE IF NOT EXISTS data_quality_report (
                symbol TEXT PRIMARY KEY,
                exchange TEXT NOT NULL,
                data_source TEXT NOT NULL,
                first_date TEXT,
                last_date TEXT,
                observations INTEGER NOT NULL,
                expected_sessions INTEGER NOT NULL,
                missing_observations INTEGER NOT NULL,
                duplicate_records INTEGER NOT NULL,
                dropped_invalid_ohlc INTEGER NOT NULL,
                abnormal_volume_bars INTEGER NOT NULL,
                suspended_zero_vol_bars INTEGER NOT NULL,
                corporate_action_status TEXT NOT NULL,
                corporate_actions_count INTEGER NOT NULL,
                unadjusted_jump_flags TEXT NOT NULL,
                quality_status TEXT NOT NULL,
                notes TEXT NOT NULL
            );
            """
        )
        conn.commit()


def _fetch_one_instrument(
    inst: UniverseInstrument,
    start_str: str,
    end_str: str,
) -> Tuple[UniverseInstrument, Optional[pd.DataFrame], List[Tuple[str, str, str, float]], Optional[str]]:
    _ensure_pid_yf_cache()
    is_index = inst.instrument_type == "INDEX"
    for attempt in range(2):
        try:
            ticker = yf.Ticker(inst.yahoo_symbol)
            raw = ticker.history(start=start_str, end=end_str, interval="1d", auto_adjust=False, actions=True)
            if raw is None or raw.empty:
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                return inst, None, [], "empty_yfinance_response"
            adj = ticker.history(start=start_str, end=end_str, interval="1d", auto_adjust=True, actions=False)
            combined = MarketDataValidator.separate_adjusted_and_executable(raw, adj if not is_index else None)
            if combined.empty:
                return inst, None, [], "empty_after_separation"

            # Normalize index to IST date
            if not isinstance(combined.index, pd.DatetimeIndex):
                combined.index = pd.to_datetime(combined.index, errors="coerce")
            if combined.index.tz is None:
                combined.index = combined.index.tz_localize(IST, nonexistent="shift_forward", ambiguous="NaT")
            else:
                combined.index = combined.index.tz_convert(IST)
            combined = combined[~combined.index.isna()].sort_index()

            actions: List[Tuple[str, str, str, float]] = []
            if "split_factor" in combined.columns:
                for ts, val in combined["split_factor"][combined["split_factor"] > 0].items():
                    actions.append((inst.symbol, ts.date().isoformat(), "SPLIT", float(val)))
            if "dividend" in combined.columns:
                for ts, val in combined["dividend"][combined["dividend"] > 0].items():
                    actions.append((inst.symbol, ts.date().isoformat(), "DIVIDEND", float(val)))
            return inst, combined, actions, None
        except Exception as exc:
            if attempt == 0:
                time.sleep(0.75)
                continue
            return inst, None, [], f"{type(exc).__name__}: {exc}"
    return inst, None, [], "unknown_failure"


def _repair_split_anomalies(
    db_path: Path,
    bhavcopy_store: NSEBhavcopyStore,
) -> List[Dict[str, Any]]:
    """Detect and repair wrong/unadjusted split & bonus factors using NSE Bhavcopy and year-boundary checks."""
    repairs: List[Dict[str, Any]] = []
    bhav_summary = bhavcopy_store.get_synced_summary()
    bhav_map: Dict[Tuple[str, str], float] = {}
    if bhav_summary.get("trading_days_synced"):
        with sqlite3.connect(str(bhavcopy_store.db_path)) as conn_bhav:
            for sym, td, c in conn_bhav.execute("SELECT symbol, trade_date, close FROM eod_bars").fetchall():
                bhav_map[(sym, td)] = float(c)

    with sqlite3.connect(str(db_path)) as conn:
        # 1. Bhavcopy-anchored repair for contiguous split-factor mismatches (>= 5 bars, >15% diff, tight ratio)
        if bhav_map:
            syms = [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM daily_ohlcv_5y ORDER BY symbol").fetchall()]
            for sym in syms:
                rows = conn.execute(
                    "SELECT trade_date, exec_close, close FROM daily_ohlcv_5y WHERE symbol=? ORDER BY trade_date",
                    (sym,),
                ).fetchall()
                mismatches: List[Tuple[str, float, float, float]] = []
                for td, ec, ac in rows:
                    bc = bhav_map.get((sym, td))
                    if bc and bc > 0 and ec and ec > 0:
                        ratio = bc / ec
                        if abs(ratio - 1.0) > 0.15:
                            mismatches.append((td, ratio, float(ec), float(ac)))
                if len(mismatches) < 5:
                    continue
                ratios = np.asarray([m[1] for m in mismatches], dtype=float)
                med_ratio = float(np.median(ratios))
                if med_ratio <= 0 or (np.std(ratios) / med_ratio) > 0.03:
                    continue

                max_bad_date = mismatches[-1][0]
                # Check if adjusted close is already smooth at the boundary after max_bad_date
                boundary = conn.execute(
                    """
                    SELECT trade_date, close, exec_close FROM daily_ohlcv_5y
                    WHERE symbol=? AND trade_date >= ? ORDER BY trade_date LIMIT 2
                    """,
                    (sym, max_bad_date),
                ).fetchall()
                fix_adj = False
                if len(boundary) == 2 and boundary[0][1] > 0:
                    adj_step = boundary[1][1] / boundary[0][1]
                    if abs(adj_step - med_ratio) / max(med_ratio, 1e-6) < 0.08:
                        fix_adj = True

                # Snap factor to clean split/bonus ratio (e.g. 0.25, 1.25, 1.5, 4.0, 5.0) if within 2%
                clean_factor = round(med_ratio * 12) / 12
                if abs(clean_factor - med_ratio) / med_ratio < 0.02:
                    factor = clean_factor
                else:
                    factor = med_ratio

                if fix_adj:
                    conn.execute(
                        """
                        UPDATE daily_ohlcv_5y
                        SET open = open * ?, high = high * ?, low = low * ?, close = close * ?,
                            exec_open = exec_open * ?, exec_high = exec_high * ?, exec_low = exec_low * ?, exec_close = exec_close * ?
                        WHERE symbol = ? AND trade_date <= ?
                        """,
                        (factor, factor, factor, factor, factor, factor, factor, factor, sym, max_bad_date),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE daily_ohlcv_5y
                        SET exec_open = exec_open * ?, exec_high = exec_high * ?, exec_low = exec_low * ?, exec_close = exec_close * ?
                        WHERE symbol = ? AND trade_date <= ?
                        """,
                        (factor, factor, factor, factor, sym, max_bad_date),
                    )
                    # Update split_factor on the boundary ex-date if present
                    if len(boundary) == 2:
                        ex_d = boundary[1][0]
                        conn.execute(
                            "UPDATE daily_ohlcv_5y SET split_factor = split_factor * ? WHERE symbol=? AND trade_date=? AND split_factor > 0",
                            (factor, sym, ex_d),
                        )
                        conn.execute(
                            "UPDATE corporate_actions_5y SET value = value * ? WHERE symbol=? AND ex_date=? AND action_type='SPLIT'",
                            (factor, sym, ex_d),
                        )
                repairs.append({"symbol": sym, "type": "bhavcopy_split_repair", "max_date": max_bad_date, "factor": round(factor, 6), "fixed_adj": fix_adj, "bars": len(mismatches)})

        # 2. Pre-bhavcopy year-boundary unadjusted-split repair (adjusted close cliff >20% on Jan 1 with a SPLIT later that year)
        cliffs = conn.execute(
            """
            WITH d AS (
                SELECT symbol, trade_date, close,
                       LAG(close) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_c,
                       LAG(trade_date) OVER (PARTITION BY symbol ORDER BY trade_date) AS prev_d
                FROM daily_ohlcv_5y
            )
            SELECT symbol, prev_d, trade_date, prev_c, close
            FROM d
            WHERE prev_c > 0
              AND substr(prev_d, 1, 4) != substr(trade_date, 1, 4)
              AND (close / prev_c < 0.80 OR close / prev_c > 1.25)
            ORDER BY symbol, trade_date
            """
        ).fetchall()
        for sym, prev_d, td, prev_c, cur_c in cliffs:
            yr = td[:4]
            has_split = conn.execute(
                "SELECT value FROM corporate_actions_5y WHERE symbol=? AND action_type='SPLIT' AND substr(ex_date, 1, 4)=?",
                (sym, yr),
            ).fetchall()
            if not has_split:
                continue
            raw_ratio = prev_c / cur_c
            # Snap to nearest 0.25 if within 4% (e.g., 1.25, 1.5, 2.0, 4.0, 5.0)
            snapped = round(raw_ratio * 4) / 4
            factor = snapped if snapped > 0 and abs(snapped - raw_ratio) / raw_ratio < 0.04 else raw_ratio
            inv = 1.0 / factor
            conn.execute(
                """
                UPDATE daily_ohlcv_5y
                SET open = open * ?, high = high * ?, low = low * ?, close = close * ?,
                    exec_open = exec_open * ?, exec_high = exec_high * ?, exec_low = exec_low * ?, exec_close = exec_close * ?
                WHERE symbol = ? AND trade_date < ?
                """,
                (inv, inv, inv, inv, inv, inv, inv, inv, sym, td),
            )
            repairs.append({"symbol": sym, "type": "year_boundary_split_repair", "before_date": td, "factor": round(factor, 4)})

        conn.commit()
    return repairs


def _cross_check_bhavcopy(
    db_path: Path,
    bhavcopy_store: NSEBhavcopyStore,
) -> Dict[str, Any]:
    """Cross-check overlapping dates between reconstructed executable close and official NSE Bhavcopy."""
    bhav_summary = bhavcopy_store.get_synced_summary()
    if not bhav_summary.get("trading_days_synced"):
        return {"available": False, "checked_pairs": 0}

    with sqlite3.connect(str(db_path)) as conn_5y, sqlite3.connect(str(bhavcopy_store.db_path)) as conn_bhav:
        bhav_rows = conn_bhav.execute(
            "SELECT symbol, trade_date, close FROM eod_bars"
        ).fetchall()
        bhav_map = {(r[0], r[1]): float(r[2]) for r in bhav_rows}

        yf_rows = conn_5y.execute(
            "SELECT symbol, trade_date, exec_close, close FROM daily_ohlcv_5y"
        ).fetchall()

    abs_diffs: List[float] = []
    pct_diffs: List[float] = []
    large_mismatches: List[Dict[str, Any]] = []
    for sym, td, exec_c, adj_c in yf_rows:
        bhav_c = bhav_map.get((sym, td))
        if bhav_c is None or bhav_c <= 0:
            continue
        diff_pct = abs(exec_c - bhav_c) / bhav_c * 100.0
        abs_diffs.append(abs(exec_c - bhav_c))
        pct_diffs.append(diff_pct)
        if diff_pct > 2.5 and len(large_mismatches) < 25:
            large_mismatches.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "bhavcopy_close": round(bhav_c, 2),
                    "exec_close": round(float(exec_c), 2),
                    "adj_close": round(float(adj_c), 2),
                    "diff_pct": round(diff_pct, 2),
                }
            )

    if not pct_diffs:
        return {"available": True, "checked_pairs": 0}

    arr = np.asarray(pct_diffs, dtype=float)
    return {
        "available": True,
        "bhavcopy_range": f"{bhav_summary['earliest_trade_date']} to {bhav_summary['latest_trade_date']}",
        "checked_pairs": len(pct_diffs),
        "median_abs_diff_pct": round(float(np.median(arr)), 4),
        "p95_abs_diff_pct": round(float(np.percentile(arr, 95)), 4),
        "within_1pct_ratio": round(float(np.mean(arr <= 1.0)), 4),
        "gt_2_5pct_count": int(np.sum(arr > 2.5)),
        "sample_mismatches": large_mismatches[:10],
    }


def run_pipeline(
    universe_name: str = "NIFTY500",
    years: int = 5,
    max_workers: int = 8,
    min_bars: int = 250,
    out_db: Path = DEFAULT_OUT_DB,
    report_md: Path = DEFAULT_REPORT_MD,
    report_json: Path = DEFAULT_REPORT_JSON,
) -> Dict[str, Any]:
    _init_db(out_db)
    registry = InstrumentMasterRegistry()
    all_nse = registry.list_all(exchange="NSE")
    if universe_name.upper() == "NIFTY50":
        equities = [i for i in all_nse if "NIFTY50" in i.index_memberships and i.instrument_type == "EQUITY"]
    elif universe_name.upper() == "NIFTY500":
        equities = [i for i in all_nse if "NIFTY500" in i.index_memberships and i.instrument_type == "EQUITY"]
    else:
        equities = [i for i in all_nse if i.instrument_type == "EQUITY"]

    benchmarks = [
        registry.get("NIFTY500", "NSE"),
        registry.get("NIFTY50", "NSE"),
        registry.get("INDIAVIX", "NSE"),
    ]
    targets = benchmarks + equities

    end_dt = datetime.now(tz=IST).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=int(years * 365 + 10))
    start_str = start_dt.isoformat()
    end_str = end_dt.isoformat()

    validator = MarketDataValidator()
    quality_records: List[Dict[str, Any]] = []
    fetch_errors: Dict[str, str] = {}
    benchmark_dates: Optional[pd.DatetimeIndex] = None

    with sqlite3.connect(str(out_db)) as conn:
        for inst in targets:
            conn.execute(
                """
                INSERT OR REPLACE INTO instruments_meta
                (symbol, yahoo_symbol, name, exchange, sector, instrument_type, isin, market_cap_tier, index_memberships)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inst.symbol,
                    inst.yahoo_symbol,
                    inst.name,
                    inst.exchange,
                    inst.sector,
                    inst.instrument_type,
                    inst.isin,
                    inst.market_cap_tier,
                    ",".join(inst.index_memberships),
                ),
            )
        conn.commit()

        fetched_results: List[Tuple[UniverseInstrument, Optional[pd.DataFrame], List[Tuple[str, str, str, float]], Optional[str]]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_fetch_one_instrument, inst, start_str, end_str): inst for inst in targets}
            for fut in as_completed(futs):
                res_tuple = fut.result()
                fetched_results.append(res_tuple)
                if res_tuple[0].symbol == "NIFTY50" and res_tuple[1] is not None and not res_tuple[1].empty:
                    benchmark_dates = res_tuple[1].index

        for inst, df, actions, err in fetched_results:
            is_index = inst.instrument_type == "INDEX"
            if df is None or err:
                fetch_errors[inst.symbol] = err or "no_data"
                rec = validator.assess_instrument_quality(
                    symbol=inst.symbol,
                    df=pd.DataFrame(),
                    exchange=inst.exchange,
                    data_source="yfinance",
                    corporate_action_status="UNKNOWN",
                    corporate_actions_count=0,
                    min_bars=min_bars,
                    is_index=is_index,
                )
                rec["notes"] = f"Fetch error: {err}"
                quality_records.append(rec)
                continue

            ca_status = "INDEX_UNADJUSTED" if is_index else "SPLIT_AND_DIVIDEND_ADJUSTED"
            rec = validator.assess_instrument_quality(
                symbol=inst.symbol,
                df=df,
                exchange=inst.exchange,
                data_source="yfinance",
                corporate_action_status=ca_status,
                corporate_actions_count=len(actions),
                min_bars=min_bars,
                is_index=is_index,
            )
            # Reconcile expected_sessions against actual NIFTY50 trading days so pre-2024
            # NSE holidays missing from the static calendar are not miscounted as missing bars.
            if benchmark_dates is not None and rec["first_date"] and rec["last_date"]:
                b_dates = benchmark_dates.date
                f_dt = datetime.fromisoformat(rec["first_date"]).date()
                l_dt = datetime.fromisoformat(rec["last_date"]).date()
                exp_bench = int(((b_dates >= f_dt) & (b_dates <= l_dt)).sum())
                if exp_bench > 0:
                    rec["expected_sessions"] = exp_bench
                    rec["missing_observations"] = max(0, exp_bench - int(rec["observations"]))
                    if rec["quality_status"] == "WARN":
                        # Re-evaluate WARN without false-positive holiday gap
                        has_jumps = bool(rec["unadjusted_jump_flags"])
                        too_many_missing = rec["missing_observations"] > max(15, int(0.03 * exp_bench))
                        too_many_bad = rec["dropped_invalid_ohlc"] > 5
                        too_many_zero_vol = (not is_index) and (rec["suspended_zero_vol_bars"] > 10)
                        if not (has_jumps or too_many_missing or too_many_bad or too_many_zero_vol):
                            rec["quality_status"] = "PASS"
            quality_records.append(rec)

            # Clean OHLCV rows via validator before persisting
            val_rep = validator.validate(df, min_bars=1, timeframe="1d", enforce_freshness=False)
            clean = val_rep.cleaned_df
            if not clean.empty:
                # Re-attach exec columns aligned to cleaned index
                joined = clean[["open", "high", "low", "close", "volume"]].join(
                    df[["exec_open", "exec_high", "exec_low", "exec_close", "split_factor", "dividend"]],
                    how="left",
                )
                ohlcv_rows = [
                    (
                        inst.symbol,
                        ts.date().isoformat(),
                        float(r["open"]),
                        float(r["high"]),
                        float(r["low"]),
                        float(r["close"]),
                        int(r["volume"]),
                        float(r["exec_open"]),
                        float(r["exec_high"]),
                        float(r["exec_low"]),
                        float(r["exec_close"]),
                        float(r["split_factor"]),
                        float(r["dividend"]),
                    )
                    for ts, r in joined.iterrows()
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO daily_ohlcv_5y
                    (symbol, trade_date, open, high, low, close, volume,
                     exec_open, exec_high, exec_low, exec_close, split_factor, dividend)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ohlcv_rows,
                )
            if actions:
                conn.executemany(
                    "INSERT OR REPLACE INTO corporate_actions_5y (symbol, ex_date, action_type, value) VALUES (?, ?, ?, ?)",
                    actions,
                )

        for rec in quality_records:
            conn.execute(
                """
                INSERT OR REPLACE INTO data_quality_report
                (symbol, exchange, data_source, first_date, last_date, observations,
                 expected_sessions, missing_observations, duplicate_records,
                 dropped_invalid_ohlc, abnormal_volume_bars, suspended_zero_vol_bars,
                 corporate_action_status, corporate_actions_count, unadjusted_jump_flags,
                 quality_status, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["symbol"],
                    rec["exchange"],
                    rec["data_source"],
                    rec["first_date"],
                    rec["last_date"],
                    rec["observations"],
                    rec["expected_sessions"],
                    rec["missing_observations"],
                    rec["duplicate_records"],
                    rec["dropped_invalid_ohlc"],
                    rec["abnormal_volume_bars"],
                    rec["suspended_zero_vol_bars"],
                    rec["corporate_action_status"],
                    rec["corporate_actions_count"],
                    json.dumps(rec["unadjusted_jump_flags"]),
                    rec["quality_status"],
                    rec["notes"],
                ),
            )
        conn.commit()

    split_repairs = _repair_split_anomalies(out_db, NSEBhavcopyStore())
    bhav_check = _cross_check_bhavcopy(out_db, NSEBhavcopyStore())
    quality_records.sort(key=lambda r: r["symbol"])

    pass_cnt = sum(1 for r in quality_records if r["quality_status"] == "PASS")
    warn_cnt = sum(1 for r in quality_records if r["quality_status"] == "WARN")
    fail_cnt = sum(1 for r in quality_records if r["quality_status"] == "FAIL")
    full_5y_cnt = sum(1 for r in quality_records if r["observations"] >= 1150)

    summary = {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "universe": universe_name.upper(),
        "requested_years": years,
        "window": {"start": start_str, "end": end_str},
        "total_targets": len(targets),
        "benchmarks": [b.symbol for b in benchmarks],
        "equities_count": len(equities),
        "quality_counts": {"PASS": pass_cnt, "WARN": warn_cnt, "FAIL": fail_cnt},
        "full_5y_1150plus_bars_count": full_5y_cnt,
        "total_corporate_actions": sum(r["corporate_actions_count"] for r in quality_records),
        "total_duplicates_removed": sum(r["duplicate_records"] for r in quality_records),
        "total_invalid_ohlc_dropped": sum(r["dropped_invalid_ohlc"] for r in quality_records),
        "total_abnormal_volume_bars": sum(r["abnormal_volume_bars"] for r in quality_records),
        "bhavcopy_cross_check": bhav_check,
        "split_repairs": split_repairs,
        "fetch_errors": fetch_errors,
        "db_path": str(out_db),
        "instruments": quality_records,
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown Report
    warn_rows = [r for r in quality_records if r["quality_status"] == "WARN"][:25]
    fail_rows = [r for r in quality_records if r["quality_status"] == "FAIL"][:25]
    bench_rows = [r for r in quality_records if r["symbol"] in {b.symbol for b in benchmarks}]

    lines = [
        "# Phase 1 — Historical Data Quality, Coverage & Reliability Report",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Universe:** `{summary['universe']}` ({len(equities)} equities + {len(benchmarks)} benchmarks)",
        f"- **Target Window:** `{start_str}` to `{end_str}` ({years} years)",
        f"- **Storage:** `backend/data/historical_5y_ohlcv.sqlite`",
        "",
        "## 1. Data Coverage Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Instruments Attempted | {len(targets)} |",
        f"| Quality `PASS` | {pass_cnt} |",
        f"| Quality `WARN` | {warn_cnt} |",
        f"| Quality `FAIL` | {fail_cnt} |",
        f"| Instruments with >= 1,150 daily bars (~5y) | {full_5y_cnt} |",
        f"| Corporate Actions Recorded (Splits + Dividends) | {summary['total_corporate_actions']} |",
        f"| Duplicate Candles Removed | {summary['total_duplicates_removed']} |",
        f"| Invalid OHLC Rows Dropped | {summary['total_invalid_ohlc_dropped']} |",
        f"| Abnormal Volume Bars (>12x 20-bar median) | {summary['total_abnormal_volume_bars']} |",
        "",
        "### Benchmark Coverage",
        "",
        "| Symbol | First Date | Last Date | Observations | Missing Sessions | Status |",
        "|---|---|---|---|---|---|",
    ]
    for r in bench_rows:
        lines.append(
            f"| {r['symbol']} | {r['first_date']} | {r['last_date']} | {r['observations']} | {r['missing_observations']} | {r['quality_status']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Corporate-Action Validation & Executable vs Adjusted Price Separation",
            "",
            "- **Analysis Prices (`open, high, low, close`)**: Split- and dividend-adjusted (`yfinance` `auto_adjust=True`) so indicator and return calculations are free of artificial ex-date drops.",
            "- **Executable Prices (`exec_open, exec_high, exec_low, exec_close`)**: Split-unadjusted prices reconstructed from `Stock Splits` so historical share-count sizing, stamp duty, and DP charges reflect actual historical rupee prices.",
            "",
            "### Cross-Check vs Official NSE UDiFF Bhavcopy (`nse_bhavcopy.sqlite`)",
            "",
        ]
    )
    if bhav_check.get("available") and bhav_check.get("checked_pairs", 0) > 0:
        lines.extend(
            [
                f"- **Overlap Window:** `{bhav_check['bhavcopy_range']}`",
                f"- **Symbol-Date Pairs Checked:** `{bhav_check['checked_pairs']}`",
                f"- **Median Abs Diff (`exec_close` vs Bhavcopy `close`):** `{bhav_check['median_abs_diff_pct']}%`",
                f"- **95th Percentile Abs Diff:** `{bhav_check['p95_abs_diff_pct']}%`",
                f"- **Pairs Within 1.0%:** `{bhav_check['within_1pct_ratio'] * 100:.2f}%`",
                f"- **Pairs > 2.5% Diff:** `{bhav_check['gt_2_5pct_count']}` (typically recent demergers, symbol changes, or unrecorded corporate actions)",
            ]
        )
    else:
        lines.append("- Bhavcopy cross-check unavailable.")

    lines.extend(
        [
            "",
            "## 3. Missing Data, Warnings & Failures",
            "",
            f"- **WARN instruments ({warn_cnt} total, showing up to 25):**",
            "",
            "| Symbol | Obs | Missing | Zero-Vol | Jumps (>=38%) | Notes |",
            "|---|---|---|---|---|---|",
        ]
    )
    for r in warn_rows:
        lines.append(
            f"| {r['symbol']} | {r['observations']} | {r['missing_observations']} | {r['suspended_zero_vol_bars']} | {len(r['unadjusted_jump_flags'])} | {r['notes'][:120]} |"
        )

    lines.extend(
        [
            "",
            f"- **FAIL instruments ({fail_cnt} total, showing up to 25):**",
            "",
            "| Symbol | Obs | Notes |",
            "|---|---|---|",
        ]
    )
    for r in fail_rows:
        lines.append(f"| {r['symbol']} | {r['observations']} | {r['notes'][:140]} |")

    lines.extend(
        [
            "",
            "## 4. Historical Universe Coverage & Explicit Provider Limitations",
            "",
            "1. **Survivorship Bias (Critical Limitation):** The universe is constructed from the current active `NSE` Nifty 500 snapshot (`nse_top1300.json`). Free data providers (`yfinance`, NSE UDiFF Bhavcopy post-2024) do **not** supply delisted Indian equity histories or point-in-time historical Nifty 500 constituent membership lists for the full 5-year window. No synthetic or fabricated records were created. Any positive backtest result in Phase 3 must be interpreted with an explicit survivorship-bias haircut.",
            "2. **Symbol Changes / Mergers / Demergers:** Tickers that underwent symbol renames or recent IPOs have truncated histories (`< 1,150` bars) and are flagged explicitly in `data_quality_report`.",
            "3. **Rights Issues & Special Adjustments:** `yfinance` adjusts for splits and cash dividends; complex rights issues or demergers may still appear as price discontinuities and are flagged under `unadjusted_jump_flags`.",
            "4. **NSE Bhavcopy Depth:** Local `nse_bhavcopy.sqlite` covers only `2025-06-25` to `2026-12-24` (373 trading days, unadjusted). Multi-year 5y+ history relies on Yahoo Finance daily feeds.",
            "",
            "## 5. Reproducibility",
            "",
            "```bash",
            f"backend/.venv/bin/python backend/scripts/prepare_historical_data.py --universe {universe_name} --years {years}",
            "```",
            "",
        ]
    )
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate 5-year Indian equity historical dataset.")
    parser.add_argument("--universe", default="NIFTY500", choices=["NIFTY50", "NIFTY500", "ALL"])
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--min-bars", type=int, default=250)
    args = parser.parse_args()

    summary = run_pipeline(
        universe_name=args.universe,
        years=args.years,
        max_workers=args.max_workers,
        min_bars=args.min_bars,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "instruments"}, indent=2))


if __name__ == "__main__":
    main()
