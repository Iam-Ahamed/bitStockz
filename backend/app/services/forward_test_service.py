"""Phase 5 Forward Paper-Testing Service for Frozen Strategy R_XSEC_RS_MONTHLY_V3.

Enforces frozen configuration integrity, NSE trading-calendar & data-freshness checks,
idempotent daily execution, duplicate-signal prevention, next-bar-open paper fills with
Indian delivery transaction costs, and isolated restart-safe persistence via StateStore.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.services.state_store import StateStore, get_state_store

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_FROZEN_CONFIG_PATH = ROOT_DIR / "docs" / "phase5_frozen_strategy_config.json"
DEFAULT_STATE_PATH = Path(__file__).resolve().parents[2] / "data" / "forward_test_state.json"
DEFAULT_5Y_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "historical_5y_ohlcv.sqlite"

LOCKED_STRATEGY_ID = "R_XSEC_RS_MONTHLY_V3"
LOCKED_VERSION = "1.1.0"
LOCKED_PARAMS = {
    "rebalance_days": 21,
    "top_n": 10,
    "exit_rank": 15,
    "lookback": 126,
    "exit_on_bear": True,
    "execution": "next_bar_open",
    "cost_mode": "DELIVERY",
}


class ForwardTestService:
    """Isolated operational runner and ledger for the 3-month forward paper test."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        state_store: Optional[StateStore] = None,
        state_path: Optional[Path] = None,
        data_loader: Optional[Callable[[date], Tuple[Optional[pd.DataFrame], Dict[str, pd.DataFrame]]]] = None,
        initial_capital: float = 1_000_000.0,
    ) -> None:
        self.config_path = Path(config_path or DEFAULT_FROZEN_CONFIG_PATH)
        self.state_store = state_store or get_state_store(
            domain="forward_test",
            json_path=state_path or DEFAULT_STATE_PATH,
        )
        self._uses_custom_loader = data_loader is not None
        self.data_loader = data_loader or self._default_load_market_data
        self.initial_capital = float(initial_capital)
        self.cost_calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
        self._lock = threading.RLock()

    def _load_and_verify_config(self, state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load frozen config JSON, verify locked invariants, and detect any hash drift."""
        if not self.config_path.exists():
            return {}, {
                "valid": False,
                "drift_detected": True,
                "config_sha256": None,
                "errors": [f"Missing frozen config file: {self.config_path}"],
            }

        raw_bytes = self.config_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            cfg = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {}, {
                "valid": False,
                "drift_detected": True,
                "config_sha256": sha256,
                "errors": [f"Invalid frozen config JSON: {exc}"],
            }

        errors: List[str] = []
        if cfg.get("strategy_id") != LOCKED_STRATEGY_ID:
            errors.append(f"strategy_id={cfg.get('strategy_id')} != {LOCKED_STRATEGY_ID}")
        if cfg.get("version") != LOCKED_VERSION:
            errors.append(f"version={cfg.get('version')} != {LOCKED_VERSION}")
        if cfg.get("auto_trading_enabled") is not False:
            errors.append("auto_trading_enabled must be False")
        if cfg.get("ml_enabled") is not False:
            errors.append("ml_enabled must be False")
        if cfg.get("promotion_eligible") is not False:
            errors.append("promotion_eligible must be False")
        if cfg.get("cash_constraint") != "no_negative_cash":
            errors.append("cash_constraint must be 'no_negative_cash'")

        params = cfg.get("parameters") or {}
        for k, expected in LOCKED_PARAMS.items():
            if params.get(k) != expected:
                errors.append(f"parameters.{k}={params.get(k)} != {expected}")

        baseline_hash = state.get("baseline_config_sha256")
        drift_detected = False
        if baseline_hash is not None and baseline_hash != sha256:
            drift_detected = True
            errors.append(f"Config SHA-256 drift detected: expected {baseline_hash[:12]}, got {sha256[:12]}")

        return cfg, {
            "valid": len(errors) == 0 and not drift_detected,
            "drift_detected": drift_detected or len(errors) > 0,
            "config_sha256": sha256,
            "baseline_config_sha256": baseline_hash or sha256,
            "errors": errors,
        }

    def _load_state(self) -> Dict[str, Any]:
        default = {
            "capital": self.initial_capital,
            "equity_curve": [self.initial_capital],
            "trading_day_counter": 0,
            "baseline_config_sha256": None,
            "completed_run_dates": [],
            "signals": [],
            "pending_orders": [],
            "open_positions": {},
            "completed_trades": [],
            "blocked_split_signals": [],
            "manual_review_flags": [],
            "run_history": [],
        }
        raw = self.state_store.read() or {}
        for k, v in default.items():
            if k not in raw:
                raw[k] = v if not isinstance(v, (list, dict)) else (list(v) if isinstance(v, list) else dict(v))
        return raw

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.state_store.write(state)

    @staticmethod
    def _default_load_market_data(as_of_date: date) -> Tuple[Optional[pd.DataFrame], Dict[str, pd.DataFrame]]:
        """Load NIFTY500 benchmark + active PASS Nifty 500 equities up to ``as_of_date``."""
        as_of_str = as_of_date.isoformat()
        bench_df: Optional[pd.DataFrame] = None
        equities: Dict[str, pd.DataFrame] = {}

        if DEFAULT_5Y_DB_PATH.exists():
            with sqlite3.connect(str(DEFAULT_5Y_DB_PATH)) as conn:
                pass_syms = [
                    r[0]
                    for r in conn.execute(
                        """
                        SELECT q.symbol FROM data_quality_report q
                        JOIN instruments_meta m ON q.symbol = m.symbol
                        WHERE m.instrument_type = 'EQUITY'
                          AND q.quality_status = 'PASS'
                          AND q.observations >= 1150
                          AND q.symbol != 'TRENT'
                        ORDER BY q.symbol
                        """
                    ).fetchall()
                ]
                b_rows = conn.execute(
                    "SELECT trade_date, open, high, low, close, volume FROM daily_ohlcv_5y WHERE symbol='NIFTY500' AND trade_date <= ? ORDER BY trade_date",
                    (as_of_str,),
                ).fetchall()
                if b_rows:
                    bench_df = pd.DataFrame(b_rows, columns=["trade_date", "open", "high", "low", "close", "volume"])
                    bench_df.index = pd.to_datetime(bench_df["trade_date"]).dt.tz_localize(IST)
                    bench_df = bench_df.drop(columns=["trade_date"])

                if pass_syms:
                    eq_rows = conn.execute(
                        f"SELECT symbol, trade_date, open, high, low, close, volume, exec_close, split_factor FROM daily_ohlcv_5y WHERE symbol IN ({','.join('?' for _ in pass_syms)}) AND trade_date <= ? ORDER BY symbol, trade_date",
                        (*pass_syms, as_of_str),
                    ).fetchall()
                    raw = pd.DataFrame(
                        eq_rows,
                        columns=["symbol", "trade_date", "open", "high", "low", "close", "volume", "exec_close", "split_factor"],
                    )
                    for sym, grp in raw.groupby("symbol", sort=True):
                        df = grp.drop(columns=["symbol"]).copy()
                        df.index = pd.to_datetime(df["trade_date"]).dt.tz_localize(IST)
                        equities[str(sym)] = df.drop(columns=["trade_date"])

        # Append newer official NSE Bhavcopy EOD bars if available beyond 5y DB tail
        bhav = NSEBhavcopyStore()
        if bhav.db_path.exists() and equities:
            with sqlite3.connect(str(bhav.db_path)) as bconn:
                max_5y = max((df.index[-1].date().isoformat() for df in equities.values() if not df.empty), default="2026-01-01")
                newer = bconn.execute(
                    "SELECT symbol, trade_date, open, high, low, close, volume FROM eod_bars WHERE trade_date > ? AND trade_date <= ? ORDER BY symbol, trade_date",
                    (max_5y, as_of_str),
                ).fetchall()
                if newer:
                    ndf = pd.DataFrame(newer, columns=["symbol", "trade_date", "open", "high", "low", "close", "volume"])
                    ndf["exec_close"] = ndf["close"]
                    ndf["split_factor"] = 0.0
                    for sym, grp in ndf.groupby("symbol"):
                        if sym not in equities:
                            continue
                        add = grp.drop(columns=["symbol"]).copy()
                        add.index = pd.to_datetime(add["trade_date"]).dt.tz_localize(IST)
                        add = add.drop(columns=["trade_date"])
                        equities[sym] = pd.concat([equities[sym], add]).sort_index()
                        equities[sym] = equities[sym][~equities[sym].index.duplicated(keep="last")]

        return bench_df, equities

    @staticmethod
    def _assess_split_and_price_anomalies(
        equities: Dict[str, pd.DataFrame],
        target_date: date,
        bhavcopy_store: Optional[NSEBhavcopyStore] = None,
        check_bhavcopy: bool = True,
        corp_actions_db: Optional[Path] = None,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Separate confirmed unadjusted split/bonus issues (blocking) from
        large price moves without corporate action (manual-review only, never blocks exits)."""
        blocked: Dict[str, str] = {}
        manual_review: Dict[str, str] = {}
        target_str = target_date.isoformat()
        bhav_map: Dict[str, float] = {}
        if check_bhavcopy:
            try:
                store = bhavcopy_store or NSEBhavcopyStore()
                if store.db_path.exists():
                    with sqlite3.connect(str(store.db_path)) as conn:
                        for sym, c in conn.execute(
                            "SELECT symbol, close FROM eod_bars WHERE trade_date = ?",
                            (target_str,),
                        ).fetchall():
                            bhav_map[str(sym)] = float(c)
            except Exception:
                bhav_map = {}

        corp_splits: Dict[str, List[Tuple[str, float]]] = {}
        ca_path = corp_actions_db if corp_actions_db is not None else (DEFAULT_5Y_DB_PATH if check_bhavcopy else None)
        if ca_path is not None and Path(ca_path).exists():
            try:
                min_ca_date = (pd.Timestamp(target_date) - pd.Timedelta(days=7)).date().isoformat()
                with sqlite3.connect(str(ca_path)) as conn:
                    for sym, ex_d, val in conn.execute(
                        "SELECT symbol, ex_date, value FROM corporate_actions_5y WHERE action_type='SPLIT' AND ex_date BETWEEN ? AND ?",
                        (min_ca_date, target_str),
                    ).fetchall():
                        if float(val) > 0 and abs(float(val) - 1.0) > 1e-4:
                            corp_splits.setdefault(str(sym), []).append((str(ex_d), float(val)))
            except Exception:
                corp_splits = {}

        for sym, df in equities.items():
            if df is None or df.empty or len(df) < 2:
                continue
            tail = df.tail(5)
            closes = pd.to_numeric(tail["close"], errors="coerce")
            pct_signed = closes.pct_change()
            pct = pct_signed.abs()
            splits = (
                pd.to_numeric(tail["split_factor"], errors="coerce").fillna(0.0)
                if "split_factor" in tail.columns
                else pd.Series(0.0, index=tail.index)
            )

            # 1. Exchange / Bhavcopy price mismatch (> 2%) confirms an unadjusted corporate action
            bhav_c = bhav_map.get(sym)
            if bhav_c and bhav_c > 0 and df.index[-1].date() == target_date:
                exec_col = "exec_close" if "exec_close" in df.columns else "close"
                exec_c = float(df[exec_col].iloc[-1])
                if exec_c > 0 and abs(exec_c - bhav_c) / bhav_c > 0.02:
                    blocked[sym] = f"bhavcopy_mismatch_{round(abs(exec_c - bhav_c) / bhav_c * 100.0, 1)}pct"
                    continue

            # 2. Corporate-actions feed check (including ratios < 1.33):
            #    Only block if unadjusted (missing split_factor when no Bhavcopy confirms, or close dropped ~1/ratio)
            if sym in corp_splits:
                for ex_d, ca_ratio in corp_splits[sym]:
                    has_sf = bool((splits > 0).any()) and any(
                        abs(float(sf) - ca_ratio) / max(ca_ratio, 1e-6) < 0.05 for sf in splits[splits > 0]
                    )
                    expected_drop = 1.0 / ca_ratio - 1.0
                    unadjusted_cliff = abs(expected_drop) > 0.03 and bool(
                        (pct_signed.sub(expected_drop).abs() < 0.06).any()
                    )
                    if unadjusted_cliff:
                        blocked[sym] = f"corp_action_split_{ca_ratio}_unadjusted_close_on_{ex_d}"
                        break
                    if not has_sf and not (bhav_c and bhav_c > 0):
                        blocked[sym] = f"corp_action_split_{ca_ratio}_unrecorded_on_{ex_d}"
                        break
                if sym in blocked:
                    continue

            # 3. Large price move alone (> 15%) WITHOUT corporate action or Bhavcopy mismatch:
            #    Flag for manual review only; do NOT suppress exits or permanently block.
            has_large_move = bool((pct > 0.15).any())
            if has_large_move:
                # Ignore if the move occurred on a properly recorded split bar
                non_split_large = bool(((pct > 0.15) & ((splits <= 1.0) | splits.isna())).any())
                if non_split_large:
                    max_chg = round(float(pct.max()) * 100.0, 2)
                    manual_review[sym] = f"large_price_move_{max_chg}pct_no_corp_action"

        return blocked, manual_review

    @staticmethod
    def _detect_unadjusted_split_symbols(
        equities: Dict[str, pd.DataFrame],
        target_date: date,
        bhavcopy_store: Optional[NSEBhavcopyStore] = None,
        check_bhavcopy: bool = True,
        corp_actions_db: Optional[Path] = None,
    ) -> Dict[str, str]:
        """Return confirmed unadjusted split/bonus symbols (delegates to _assess_split_and_price_anomalies)."""
        blocked, _ = ForwardTestService._assess_split_and_price_anomalies(
            equities,
            target_date,
            bhavcopy_store=bhavcopy_store,
            check_bhavcopy=check_bhavcopy,
            corp_actions_db=corp_actions_db,
        )
        return blocked

    @staticmethod
    def refresh_daily_market_metadata(db_path: Path = DEFAULT_5Y_DB_PATH) -> Dict[str, Any]:
        """Refresh latest NIFTY500 benchmark bars and recent corporate actions in historical_5y_ohlcv.sqlite."""
        if not db_path.exists():
            return {"updated_bench_bars": 0, "updated_corp_actions": 0}
        try:
            import yfinance as yf
        except Exception as exc:
            return {"error": str(exc)}

        updated_bench = 0
        updated_ca = 0
        try:
            t_bench = yf.Ticker("^CRSLDX")
            bdf = t_bench.history(period="10d", interval="1d", auto_adjust=True, actions=False)
            if bdf is not None and not bdf.empty:
                bdf.columns = [str(c).lower() for c in bdf.columns]
                rows = []
                for ts, r in bdf.iterrows():
                    td = ts.date().isoformat() if hasattr(ts, "date") else str(ts)[:10]
                    c = float(r["close"])
                    rows.append((
                        "NIFTY500", td, float(r["open"]), float(r["high"]), float(r["low"]), c, int(r.get("volume", 0) or 0),
                        float(r["open"]), float(r["high"]), float(r["low"]), c, 0.0, 0.0,
                    ))
                with sqlite3.connect(str(db_path)) as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO daily_ohlcv_5y
                        (symbol, trade_date, open, high, low, close, volume,
                         exec_open, exec_high, exec_low, exec_close, split_factor, dividend)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                    conn.commit()
                updated_bench = len(rows)
        except Exception as exc:
            logger.warning("refresh_daily_bench_failed", error=str(exc))
        return {"updated_bench_bars": updated_bench, "updated_corp_actions": updated_ca}

    def run_daily_step(self, run_date: Optional[date] = None) -> Dict[str, Any]:
        """Execute one idempotent EOD forward-test step for ``run_date`` (defaults to today IST)."""
        with self._lock:
            target_date = run_date or datetime.now(tz=IST).date()
            target_str = target_date.isoformat()
            state = self._load_state()
            cfg, cfg_check = self._load_and_verify_config(state)

            if not cfg_check["valid"]:
                run_rec = {
                    "run_date": target_str,
                    "executed_at": datetime.now(tz=IST).isoformat(),
                    "status": "BLOCKED_CONFIG_DRIFT",
                    "errors": cfg_check["errors"],
                }
                state["run_history"].append(run_rec)
                state["run_history"] = state["run_history"][-100:]
                self._save_state(state)
                logger.error("forward_test_blocked_config_drift", run_date=target_str, errors=cfg_check["errors"])
                return run_rec

            if state.get("baseline_config_sha256") is None:
                state["baseline_config_sha256"] = cfg_check["config_sha256"]

            if not NSETradingCalendar.is_trading_day(target_date):
                run_rec = {
                    "run_date": target_str,
                    "executed_at": datetime.now(tz=IST).isoformat(),
                    "status": "SKIPPED_HOLIDAY",
                }
                state["run_history"].append(run_rec)
                state["run_history"] = state["run_history"][-100:]
                self._save_state(state)
                return run_rec

            if target_str in set(state.get("completed_run_dates") or []):
                return {
                    "run_date": target_str,
                    "executed_at": datetime.now(tz=IST).isoformat(),
                    "status": "SKIPPED_DUPLICATE",
                }

            bench_df, equities = self.data_loader(target_date)
            if bench_df is None or bench_df.empty or not equities:
                run_rec = {
                    "run_date": target_str,
                    "executed_at": datetime.now(tz=IST).isoformat(),
                    "status": "SKIPPED_NO_DATA",
                    "error": "Benchmark or equity EOD data unavailable.",
                }
                state["run_history"].append(run_rec)
                state["run_history"] = state["run_history"][-100:]
                self._save_state(state)
                return run_rec

            latest_bench_date = bench_df.index[-1].date()
            if latest_bench_date < target_date:
                run_rec = {
                    "run_date": target_str,
                    "executed_at": datetime.now(tz=IST).isoformat(),
                    "status": "SKIPPED_STALE_DATA",
                    "latest_bench_date": latest_bench_date.isoformat(),
                }
                state["run_history"].append(run_rec)
                state["run_history"] = state["run_history"][-100:]
                self._save_state(state)
                return run_rec

            # -----------------------------------------------------------------
            # Stage 1: Fill Pending Orders from Previous Trading Session at Today's Open
            # -----------------------------------------------------------------
            params = cfg["parameters"]
            top_n = int(params["top_n"])
            exit_rank = int(params["exit_rank"])
            lookback = int(params["lookback"])
            rebalance_days = int(params["rebalance_days"])
            exit_on_bear = bool(params["exit_on_bear"])

            sig_by_id = {s["signal_id"]: s for s in state["signals"]}
            still_pending: List[Dict[str, Any]] = []
            fills_executed = 0

            split_blocked, manual_review = self._assess_split_and_price_anomalies(
                equities,
                target_date,
                check_bhavcopy=not self._uses_custom_loader,
            )
            blocked_today: List[Dict[str, str]] = []
            if split_blocked:
                for b_sym, b_reason in sorted(split_blocked.items()):
                    blocked_today.append({"date": target_str, "symbol": b_sym, "reason": b_reason})
                state["blocked_split_signals"].extend(blocked_today)
                state["blocked_split_signals"] = state["blocked_split_signals"][-200:]
            manual_review_today: List[Dict[str, str]] = []
            if manual_review:
                for m_sym, m_reason in sorted(manual_review.items()):
                    manual_review_today.append({"date": target_str, "symbol": m_sym, "reason": m_reason})
                state["manual_review_flags"].extend(manual_review_today)
                state["manual_review_flags"] = state["manual_review_flags"][-200:]

            # Process SELL exits first, then BUY entries
            ordered_pending = sorted(state["pending_orders"], key=lambda o: (0 if o["side"] == "SELL" else 1, o["symbol"]))
            for order in ordered_pending:
                sym = order["symbol"]
                if sym in split_blocked:
                    still_pending.append(order)
                    continue
                df = equities.get(sym)
                if df is None or df.empty or df.index[-1].date() != target_date:
                    order["age_days"] = int(order.get("age_days", 0)) + 1
                    if order["age_days"] >= 2 and order["side"] == "BUY":
                        if order["signal_id"] in sig_by_id:
                            sig_by_id[order["signal_id"]]["status"] = "EXPIRED"
                    else:
                        still_pending.append(order)
                    continue

                bar = df.iloc[-1]
                prev_close = float(df.iloc[-2]["close"]) if len(df) >= 2 else float(bar["close"])
                bar_open = float(bar["open"])
                bar_high = float(bar["high"])
                bar_low = float(bar["low"])
                bar_close = float(bar["close"])
                bar_vol = float(bar["volume"])
                is_halted = bar_vol <= 0 or bar_open <= 0
                is_circuit = prev_close > 0 and abs(bar_close - prev_close) / prev_close >= 0.198 and bar_high == bar_low

                if is_halted or is_circuit:
                    order["age_days"] = int(order.get("age_days", 0)) + 1
                    if order["age_days"] >= 2 and order["side"] == "BUY":
                        if order["signal_id"] in sig_by_id:
                            sig_by_id[order["signal_id"]]["status"] = "EXPIRED"
                    else:
                        still_pending.append(order)
                    continue

                turn_20 = float((df["close"] * df["volume"]).tail(20).mean()) if len(df) >= 1 else 50_000_000.0
                if order["side"] == "SELL":
                    pos = state["open_positions"].pop(sym, None)
                    if pos is None:
                        continue
                    qty = int(pos["quantity"])
                    leg_out = self.cost_calc.calculate_leg(
                        "SELL", bar_open, qty, avg_bar_turnover_inr=max(turn_20, 100_000.0), is_opening=False, mode="DELIVERY"
                    )
                    gross = (bar_open - float(pos["entry_price"])) * qty
                    tot_cost = float(pos["entry_cost_inr"]) + leg_out.total_cost_inr
                    net = gross - tot_cost
                    ret_pct = (net / max(float(pos["entry_price"]) * qty, 1.0)) * 100.0
                    state["capital"] = round(float(state["capital"]) + net, 2)
                    state["completed_trades"].append(
                        {
                            "trade_id": pos["trade_id"],
                            "signal_id": pos["signal_id"],
                            "symbol": sym,
                            "strategy_id": LOCKED_STRATEGY_ID,
                            "regime": pos["regime"],
                            "signal_timestamp": pos["signal_timestamp"],
                            "reference_price": pos["reference_price"],
                            "entry_timestamp": pos["entry_timestamp"],
                            "next_bar_open": round(float(pos["entry_price"]), 2),
                            "executable_entry_price": round(float(pos["executable_entry_price"]), 4),
                            "stop_loss": pos["stop_loss"],
                            "target": pos["target"],
                            "quantity": qty,
                            "position_size_inr": pos["position_size_inr"],
                            "exit_timestamp": target_str,
                            "exit_price": round(bar_open, 2),
                            "exit_reason": order.get("reason", "REBALANCE_EXIT"),
                            "gross_pnl_inr": round(gross, 2),
                            "transaction_costs_inr": round(tot_cost, 2),
                            "net_pnl_inr": round(net, 2),
                            "net_return_pct": round(ret_pct, 3),
                        }
                    )
                    fills_executed += 1
                elif order["side"] == "BUY":
                    if sym in state["open_positions"] or len(state["open_positions"]) >= top_n:
                        if order["signal_id"] in sig_by_id:
                            sig_by_id[order["signal_id"]]["status"] = "INVALIDATED"
                        continue
                    deployed_cost = sum(
                        float(p["position_size_inr"]) + float(p["entry_cost_inr"])
                        for p in state["open_positions"].values()
                    )
                    available_cash = max(0.0, float(state["capital"]) - deployed_cost)
                    slot_cap = min(float(state["capital"]) / top_n, available_cash)
                    prior_vol = float(df.iloc[-2]["volume"]) if len(df) >= 2 else bar_vol
                    vol_cap = max(1, int(prior_vol * 0.05))
                    qty = min(int(slot_cap // bar_open), vol_cap)
                    if qty <= 0:
                        if order["signal_id"] in sig_by_id:
                            sig_by_id[order["signal_id"]]["status"] = "INVALIDATED"
                        continue
                    leg_in = self.cost_calc.calculate_leg(
                        "BUY", bar_open, qty, avg_bar_turnover_inr=max(turn_20, 100_000.0), is_opening=True, mode="DELIVERY"
                    )
                    while qty > 0 and (bar_open * qty + leg_in.total_cost_inr) > available_cash:
                        qty -= 1
                        if qty > 0:
                            leg_in = self.cost_calc.calculate_leg(
                                "BUY", bar_open, qty, avg_bar_turnover_inr=max(turn_20, 100_000.0), is_opening=True, mode="DELIVERY"
                            )
                    if qty <= 0:
                        if order["signal_id"] in sig_by_id:
                            sig_by_id[order["signal_id"]]["status"] = "INVALIDATED"
                        continue
                    if order["signal_id"] in sig_by_id:
                        sig_by_id[order["signal_id"]]["status"] = "FILLED"
                        sig_by_id[order["signal_id"]]["next_bar_open"] = round(bar_open, 2)
                        sig_by_id[order["signal_id"]]["executable_entry_price"] = round(leg_in.effective_price, 4)
                    state["open_positions"][sym] = {
                        "trade_id": f"FT-{sym}-{target_str}-{uuid.uuid4().hex[:6]}",
                        "signal_id": order["signal_id"],
                        "symbol": sym,
                        "regime": order["regime"],
                        "signal_timestamp": order["signal_timestamp"],
                        "reference_price": order["reference_price"],
                        "entry_timestamp": target_str,
                        "entry_price": round(bar_open, 2),
                        "executable_entry_price": round(leg_in.effective_price, 4),
                        "stop_loss": order.get("stop_loss"),
                        "target": order.get("target"),
                        "quantity": qty,
                        "position_size_inr": round(bar_open * qty, 2),
                        "entry_cost_inr": round(leg_in.total_cost_inr, 2),
                    }
                    fills_executed += 1

            state["pending_orders"] = still_pending

            # -----------------------------------------------------------------
            # Stage 2: Check Open Positions for Protective Stop-Loss / Gap-Stop
            # -----------------------------------------------------------------
            for sym in list(state["open_positions"].keys()):
                pos = state["open_positions"][sym]
                sl = pos.get("stop_loss")
                if sl is None:
                    continue
                df = equities.get(sym)
                if df is None or df.empty or df.index[-1].date() != target_date:
                    continue
                bar = df.iloc[-1]
                bar_vol = float(bar["volume"])
                if bar_vol <= 0:
                    continue
                bar_open = float(bar["open"])
                bar_low = float(bar["low"])
                exit_px = None
                exit_reason = ""
                if bar_open <= float(sl):
                    exit_px = bar_open
                    exit_reason = "GAP_THROUGH_STOP"
                elif bar_low <= float(sl):
                    exit_px = float(sl)
                    exit_reason = "STOP_LOSS"
                if exit_px is not None:
                    pos = state["open_positions"].pop(sym)
                    qty = int(pos["quantity"])
                    turn_20 = float((df["close"] * df["volume"]).tail(20).mean())
                    leg_out = self.cost_calc.calculate_leg(
                        "SELL", exit_px, qty, avg_bar_turnover_inr=max(turn_20, 100_000.0), is_opening=False, mode="DELIVERY"
                    )
                    gross = (exit_px - float(pos["entry_price"])) * qty
                    tot_cost = float(pos["entry_cost_inr"]) + leg_out.total_cost_inr
                    net = gross - tot_cost
                    ret_pct = (net / max(float(pos["entry_price"]) * qty, 1.0)) * 100.0
                    state["capital"] = round(float(state["capital"]) + net, 2)
                    state["completed_trades"].append(
                        {
                            "trade_id": pos["trade_id"],
                            "signal_id": pos["signal_id"],
                            "symbol": sym,
                            "strategy_id": LOCKED_STRATEGY_ID,
                            "regime": pos["regime"],
                            "signal_timestamp": pos["signal_timestamp"],
                            "reference_price": pos["reference_price"],
                            "entry_timestamp": pos["entry_timestamp"],
                            "next_bar_open": round(float(pos["entry_price"]), 2),
                            "executable_entry_price": round(float(pos["executable_entry_price"]), 4),
                            "stop_loss": pos["stop_loss"],
                            "target": pos["target"],
                            "quantity": qty,
                            "position_size_inr": pos["position_size_inr"],
                            "exit_timestamp": target_str,
                            "exit_price": round(exit_px, 2),
                            "exit_reason": exit_reason,
                            "gross_pnl_inr": round(gross, 2),
                            "transaction_costs_inr": round(tot_cost, 2),
                            "net_pnl_inr": round(net, 2),
                            "net_return_pct": round(ret_pct, 3),
                        }
                    )
                    fills_executed += 1

            # -----------------------------------------------------------------
            # Stage 3: Generate EOD Signals on Today's Close (for Next-Bar Open)
            # -----------------------------------------------------------------
            b_close = bench_df["close"]
            b_sma200 = float(b_close.rolling(200, min_periods=60).mean().iloc[-1])
            b_cur = float(b_close.iloc[-1])
            bull_mkt = b_cur > b_sma200
            regime_label = "BULL_INDEX" if bull_mkt else "BEAR_INDEX"

            day_idx = int(state["trading_day_counter"])
            is_rebalance_day = (day_idx % rebalance_days == 0)
            signals_generated = 0
            existing_sig_keys = {(s["symbol"], s["signal_timestamp"], s["side"]) for s in state["signals"]}

            if not bull_mkt and exit_on_bear:
                # Invalidate unfilled BUYs and schedule next-open exit for all open positions
                for o in state["pending_orders"]:
                    if o["side"] == "BUY" and o["signal_id"] in sig_by_id:
                        sig_by_id[o["signal_id"]]["status"] = "INVALIDATED"
                state["pending_orders"] = [o for o in state["pending_orders"] if o["side"] == "SELL"]
                for sym in sorted(state["open_positions"].keys()):
                    if sym in split_blocked:
                        continue
                    if any(o["symbol"] == sym and o["side"] == "SELL" for o in state["pending_orders"]):
                        continue
                    df = equities.get(sym)
                    ref_px = round(float(df["close"].iloc[-1]), 2) if df is not None and not df.empty else state["open_positions"][sym]["entry_price"]
                    sig_id = f"FSIG-{sym}-{target_str}-SELL"
                    sig_rec = {
                        "signal_id": sig_id,
                        "strategy_id": LOCKED_STRATEGY_ID,
                        "strategy_version": LOCKED_VERSION,
                        "symbol": sym,
                        "side": "SELL",
                        "signal_timestamp": target_str,
                        "reference_price": ref_px,
                        "stop_loss": None,
                        "target": None,
                        "ml_probability": None,
                        "regime": regime_label,
                        "status": "PENDING_NEXT_OPEN",
                        "market_data": {"bench_close": round(b_cur, 2), "bench_sma200": round(b_sma200, 2)},
                    }
                    if (sym, target_str, "SELL") not in existing_sig_keys:
                        state["signals"].append(sig_rec)
                        state["pending_orders"].append({"signal_id": sig_id, "symbol": sym, "side": "SELL", "reason": "BEAR_INDEX_EXIT", "age_days": 0})
                        signals_generated += 1
            elif bull_mkt and is_rebalance_day:
                ranked: List[Tuple[str, float, float, float, float, float]] = []
                for sym, df in equities.items():
                    if sym in split_blocked:
                        continue
                    if df.empty or len(df) < lookback + 5 or df.index[-1].date() != target_date:
                        continue
                    c = df["close"]
                    cur_c = float(c.iloc[-1])
                    s50 = float(c.rolling(50, min_periods=20).mean().iloc[-1])
                    s200 = float(c.rolling(200, min_periods=60).mean().iloc[-1])
                    if not (cur_c > s200 and cur_c > s50):
                        continue
                    ret_lb = float((cur_c / float(c.iloc[-1 - lookback])) - 1.0)
                    vol20 = float(c.pct_change().tail(20).std())
                    if not np.isfinite(vol20) or vol20 <= 0:
                        continue
                    tr_s = pd.concat(
                        [df["high"] - df["low"], (df["high"] - c.shift(1)).abs(), (df["low"] - c.shift(1)).abs()],
                        axis=1,
                    ).max(axis=1)
                    atr14 = float(tr_s.tail(14).mean())
                    ranked.append((sym, ret_lb / vol20, cur_c, s50, s200, atr14))

                ranked.sort(key=lambda x: x[1], reverse=True)
                rank_map = {r[0]: idx + 1 for idx, r in enumerate(ranked)}

                # Schedule exits for open positions falling below exit_rank or SMA50
                for sym in sorted(state["open_positions"].keys()):
                    if sym in split_blocked:
                        continue
                    rk = rank_map.get(sym)
                    if rk is None or rk > exit_rank:
                        if any(o["symbol"] == sym and o["side"] == "SELL" for o in state["pending_orders"]):
                            continue
                        df = equities.get(sym)
                        ref_px = round(float(df["close"].iloc[-1]), 2) if df is not None and not df.empty else state["open_positions"][sym]["entry_price"]
                        sig_id = f"FSIG-{sym}-{target_str}-SELL"
                        sig_rec = {
                            "signal_id": sig_id,
                            "strategy_id": LOCKED_STRATEGY_ID,
                            "strategy_version": LOCKED_VERSION,
                            "symbol": sym,
                            "side": "SELL",
                            "signal_timestamp": target_str,
                            "reference_price": ref_px,
                            "stop_loss": None,
                            "target": None,
                            "ml_probability": None,
                            "regime": regime_label,
                            "status": "PENDING_NEXT_OPEN",
                            "market_data": {"rank": rk, "bench_close": round(b_cur, 2)},
                        }
                        if (sym, target_str, "SELL") not in existing_sig_keys:
                            state["signals"].append(sig_rec)
                            state["pending_orders"].append({"signal_id": sig_id, "symbol": sym, "side": "SELL", "reason": "REBALANCE_RANK_EXIT", "age_days": 0})
                            signals_generated += 1

                # Schedule entries for Top-N leaders not currently held
                for idx, (sym, score, cur_c, s50, s200, atr14) in enumerate(ranked[:top_n]):
                    if sym in split_blocked:
                        continue
                    if sym in state["open_positions"]:
                        continue
                    if (sym, target_str, "BUY") in existing_sig_keys:
                        continue
                    # Protective stop-loss floor (2.5 * ATR14); uncapped target (None)
                    sl_px = round(max(0.05, cur_c - 2.5 * atr14), 2) if atr14 > 0 else round(s50, 2)
                    sig_id = f"FSIG-{sym}-{target_str}-BUY"
                    sig_rec = {
                        "signal_id": sig_id,
                        "strategy_id": LOCKED_STRATEGY_ID,
                        "strategy_version": LOCKED_VERSION,
                        "symbol": sym,
                        "side": "BUY",
                        "signal_timestamp": target_str,
                        "reference_price": round(cur_c, 2),
                        "stop_loss": sl_px,
                        "target": None,
                        "ml_probability": None,
                        "regime": regime_label,
                        "status": "PENDING_NEXT_OPEN",
                        "market_data": {
                            "rank": idx + 1,
                            "rs_score": round(score, 4),
                            "sma_50": round(s50, 2),
                            "sma_200": round(s200, 2),
                            "atr_14": round(atr14, 2),
                            "bench_close": round(b_cur, 2),
                            "bench_sma200": round(b_sma200, 2),
                        },
                    }
                    state["signals"].append(sig_rec)
                    state["pending_orders"].append(
                        {
                            "signal_id": sig_id,
                            "symbol": sym,
                            "side": "BUY",
                            "signal_timestamp": target_str,
                            "reference_price": round(cur_c, 2),
                            "stop_loss": sl_px,
                            "target": None,
                            "regime": regime_label,
                            "age_days": 0,
                        }
                    )
                    signals_generated += 1

            # Mark-to-market portfolio equity for drawdown tracking
            unrealized = 0.0
            for sym, pos in state["open_positions"].items():
                df = equities.get(sym)
                if df is not None and not df.empty:
                    cur_px = float(df["close"].iloc[-1])
                    unrealized += (cur_px - float(pos["entry_price"])) * int(pos["quantity"])
            total_eq = round(float(state["capital"]) + unrealized, 2)
            state["equity_curve"].append(total_eq)
            state["trading_day_counter"] = day_idx + 1
            state["completed_run_dates"].append(target_str)

            run_rec = {
                "run_date": target_str,
                "executed_at": datetime.now(tz=IST).isoformat(),
                "status": "EXECUTED",
                "regime": regime_label,
                "is_rebalance_day": is_rebalance_day,
                "fills_executed": fills_executed,
                "signals_generated": signals_generated,
                "open_positions": len(state["open_positions"]),
                "portfolio_equity_inr": total_eq,
                "blocked_split_symbols": [b["symbol"] for b in blocked_today],
                "manual_review_symbols": [m["symbol"] for m in manual_review_today],
            }
            state["run_history"].append(run_rec)
            state["run_history"] = state["run_history"][-100:]
            self._save_state(state)
            return run_rec

    def get_dashboard(self) -> Dict[str, Any]:
        """Compute isolated Phase 5 forward-testing dashboard from persisted forward-test state."""
        with self._lock:
            state = self._load_state()
            cfg, cfg_check = self._load_and_verify_config(state)
            signals = list(state.get("signals") or [])
            closed = list(state.get("completed_trades") or [])
            open_pos = dict(state.get("open_positions") or {})
            eq_curve = list(state.get("equity_curve") or [self.initial_capital])

            total_signals = len(signals)
            executable_signals = sum(1 for s in signals if s.get("status") in ("FILLED", "PENDING_NEXT_OPEN"))
            expired_signals = sum(1 for s in signals if s.get("status") == "EXPIRED")
            invalidated_signals = sum(1 for s in signals if s.get("status") == "INVALIDATED")

            wins = [t for t in closed if float(t.get("net_pnl_inr", 0.0)) > 0]
            losses = [t for t in closed if float(t.get("net_pnl_inr", 0.0)) < 0]
            win_rets = [float(t.get("net_return_pct", 0.0)) for t in wins]
            loss_rets = [abs(float(t.get("net_return_pct", 0.0))) for t in losses]
            pw = len(wins) / len(closed) if closed else 0.0
            avg_w = float(np.mean(win_rets)) if win_rets else 0.0
            avg_l = float(np.mean(loss_rets)) if loss_rets else 0.0
            net_exp = round(pw * avg_w - (1.0 - pw) * avg_l, 2) if closed else 0.0

            w_pnl = sum(float(t.get("net_pnl_inr", 0.0)) for t in wins)
            l_pnl = sum(abs(float(t.get("net_pnl_inr", 0.0))) for t in losses)
            pf = round(w_pnl / l_pnl, 2) if l_pnl > 0 else (99.99 if w_pnl > 0 else 0.0)

            eq_arr = np.asarray(eq_curve, dtype=float)
            peak = np.maximum.accumulate(eq_arr)
            max_dd = round(float(np.max(((peak - eq_arr) / np.where(peak > 0, peak, 1.0)) * 100.0)), 2) if len(eq_arr) else 0.0

            strat_perf: Dict[str, Dict[str, Any]] = {}
            for t in closed:
                st = str(t.get("strategy_id") or LOCKED_STRATEGY_ID)
                b = strat_perf.setdefault(st, {"trades": 0, "wins": 0, "net_pnl_inr": 0.0})
                b["trades"] += 1
                if float(t.get("net_pnl_inr", 0.0)) > 0:
                    b["wins"] += 1
                b["net_pnl_inr"] = round(b["net_pnl_inr"] + float(t.get("net_pnl_inr", 0.0)), 2)

            regime_perf: Dict[str, Dict[str, Any]] = {}
            for s in signals:
                reg = str(s.get("regime") or "UNKNOWN")
                rb = regime_perf.setdefault(reg, {"signals": 0, "filled": 0})
                rb["signals"] += 1
                if s.get("status") == "FILLED":
                    rb["filled"] += 1

            bt_exp = (cfg.get("backtest_expectations_oos") or {}) if cfg else {}
            diff = None
            if closed and bt_exp:
                diff = {
                    "expectancy_diff_pct": round(net_exp - float(bt_exp.get("net_expectancy_pct", 0.0)), 2),
                    "profit_factor_diff": round(pf - float(bt_exp.get("profit_factor", 0.0)), 2),
                    "win_rate_diff_pct": round(pw * 100.0 - float(bt_exp.get("win_rate_pct", 0.0)), 2),
                }

            return {
                "status": cfg.get("status", "PROVISIONAL") if cfg else "PROVISIONAL",
                "auto_trading_enabled": False,
                "ml_enabled": False,
                "promotion_eligible": False,
                "frozen_config": cfg,
                "config_verification": cfg_check,
                "backtest_expectations_oos": bt_exp,
                "backtest_expectations_test": (cfg.get("backtest_expectations_test") or {}) if cfg else {},
                "total_signals": total_signals,
                "executable_signals": executable_signals,
                "pending_orders_count": len(state.get("pending_orders") or []),
                "open_positions_count": len(open_pos),
                "expired_signals": expired_signals,
                "invalidated_signals": invalidated_signals,
                "expired_or_invalidated_signals": expired_signals + invalidated_signals,
                "blocked_split_signals_count": len(state.get("blocked_split_signals") or []),
                "blocked_split_signals": list(state.get("blocked_split_signals") or [])[-20:],
                "manual_review_flags_count": len(state.get("manual_review_flags") or []),
                "manual_review_flags": list(state.get("manual_review_flags") or [])[-20:],
                "completed_trades": len(closed),
                "winning_trades": len(wins),
                "losing_trades": len(losses),
                "net_expectancy_pct": net_exp,
                "profit_factor": pf,
                "max_drawdown_pct": max_dd,
                "current_capital_inr": round(float(state.get("capital", self.initial_capital)), 2),
                "strategy_wise_performance": strat_perf,
                "market_regime_performance": regime_perf,
                "model_calibration": None,
                "backtest_vs_forward_diff": diff,
                "run_history": list(state.get("run_history") or [])[-30:],
            }


_shared_forward_test_service: Optional[ForwardTestService] = None
_ft_lock = threading.Lock()


def get_shared_forward_test_service() -> ForwardTestService:
    global _shared_forward_test_service
    if _shared_forward_test_service is None:
        with _ft_lock:
            if _shared_forward_test_service is None:
                _shared_forward_test_service = ForwardTestService()
    return _shared_forward_test_service
