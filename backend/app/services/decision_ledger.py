"""Full Signal Decision Ledger & Daily Rolling 30-Trade Strategy Auto-Disable Service."""

import copy
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.schemas.signal import SignalAction, SignalOut
from app.services.state_store import get_state_store

DEFAULT_LEDGER_PATH = Path(__file__).resolve().parents[2] / "data" / "signal_decision_ledger.json"

_HORIZON_HOLDING_BARS = {
    "scalping": 3,
    "intraday": 4,
    "short_term": 7,
    "swing": 20,
}


class SignalDecisionLedgerService:
    """Persists full signal decisions (gates, risk audit, timestamp, outcome) & auto-disables losing strategies."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = state_path or DEFAULT_LEDGER_PATH
        self._store = get_state_store("signal_decision_ledger", self.state_path)
        # The ledger is large (over 10 MB) and a scan asks for it many times: once per
        # symbol lookup and once per strategy-disabled check. Keep the parsed document and
        # reload it only when the file on disk changes.
        self._cache_state: Optional[Dict[str, Any]] = None
        self._cache_mtime_ns: Optional[int] = None
        # Postgres-backed stores have no file mtime to poll. Cache the parsed document for a
        # short window instead, and invalidate immediately on local writes.
        self._cache_loaded_monotonic: Optional[float] = None
        self._cache_lock = threading.RLock()

    CACHE_TTL_SECONDS = 15.0

    def _file_mtime_ns(self) -> Optional[int]:
        path = getattr(self._store, "path", None)
        if path is None:
            return None
        try:
            return Path(path).stat().st_mtime_ns
        except OSError:
            return None

    def _load(self) -> Dict[str, Any]:
        with self._cache_lock:
            mtime = self._file_mtime_ns()
            if self._cache_state is not None:
                if mtime is not None:
                    if mtime == self._cache_mtime_ns:
                        return copy.deepcopy(self._cache_state)
                elif (
                    self._cache_loaded_monotonic is not None
                    and (time.monotonic() - self._cache_loaded_monotonic) < self.CACHE_TTL_SECONDS
                ):
                    return copy.deepcopy(self._cache_state)
            data = self._store.read()
            if not isinstance(data, dict):
                data = {
                    "entries": [],
                    "disabled_strategies": {},
                    "strategy_rolling_metrics": {},
                    "last_health_check_at": None,
                }
            else:
                data.setdefault("entries", [])
                data.setdefault("disabled_strategies", {})
                data.setdefault("strategy_rolling_metrics", {})
                data.setdefault("last_health_check_at", None)
            self._cache_state = data
            self._cache_mtime_ns = mtime
            self._cache_loaded_monotonic = time.monotonic()
            return copy.deepcopy(data)

    def _save(self, state: Dict[str, Any]) -> None:
        with self._cache_lock:
            snapshot = copy.deepcopy(state)
            snapshot["entries"] = list(snapshot.get("entries", []))[:2500]
            self._store.write(snapshot)
            self._cache_state = snapshot
            self._cache_mtime_ns = self._file_mtime_ns()
            self._cache_loaded_monotonic = time.monotonic()

    @staticmethod
    def _build_entry_dict(signal: SignalOut, data_source: str = "") -> Dict[str, Any]:
        gate_map = {
            str(g.get("gate")): {
                "passed": bool(g.get("passed")),
                "reason": str(g.get("reason", "")),
            }
            for g in (signal.entry_quality_gates or [])
            if g.get("gate")
        }
        rp = signal.risk_plan
        stage_trace = [dict(t) for t in (getattr(signal, "stage_trace", None) or [])]
        blocked_stage = next(
            (
                str(t.get("stage"))
                for t in stage_trace
                if not t.get("passed") and not t.get("skipped")
            ),
            None,
        )
        arbitration = {
            "reasons_pass": list(getattr(signal, "reasons_pass", None) or []),
            "reasons_block": list(getattr(signal, "reasons_block", None) or []),
            "stage_trace": stage_trace,
            "blocked_stage": blocked_stage,
            "lifecycle_state": getattr(signal, "lifecycle_state", None),
            "disclaimer": getattr(signal, "disclaimer", ""),
        }
        risk_audit = {
            "approved": bool(rp.approved),
            "rejection_reason": rp.rejection_reason,
            "reasons": list(rp.risk_reasons or []),
            "warnings": list(rp.risk_warnings or []),
            "position_size_multiplier": float(rp.position_size_multiplier),
            "suggested_quantity": int(rp.suggested_quantity),
            "capped_at_htf_level": rp.capped_at_htf_level,
        }
        return {
            "signal_id": signal.signal_id or f"SIG-{signal.symbol}-{int(datetime.now(timezone.utc).timestamp())}",
            "symbol": signal.symbol.upper(),
            "exchange": signal.exchange.upper(),
            "horizon": signal.horizon.value,
            "timeframe": signal.timeframe,
            "action": signal.action.value,
            "decision_tier": signal.decision_tier,
            "idea_direction": signal.idea_direction,
            "strategy_id": signal.strategy_id or signal.strategy_name or "MULTI_ENGINE_CONFLUENCE",
            "strategy_name": signal.strategy_name or signal.strategy_id or "MULTI_ENGINE_CONFLUENCE",
            "entry_type": signal.entry_type,
            "entry_price": float(rp.entry_price),
            "stop_loss": rp.stop_loss,
            "target_1": rp.target_1,
            "target_2": rp.target_2,
            "risk_reward_ratio": rp.risk_reward_ratio,
            "gate_pass_fail_map": gate_map,
            "blocking_reasons": list(signal.blocking_reasons or []),
            "arbitration": arbitration,
            "risk_gate_audit": risk_audit,
            "data_timestamp": signal.last_data_update,
            "is_delayed_data": bool(signal.is_delayed_data),
            "is_stale": bool(signal.is_stale),
            "data_freshness_label": signal.data_freshness_label,
            "data_source": data_source,
            "ml_probability": signal.ml_probability,
            "model_version": getattr(signal, "model_version", None),
            "model_scope": getattr(signal, "model_scope", None),
            "regime": signal.regime,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "realized_outcome": {
                "status": "SKIPPED_WAIT" if signal.action == SignalAction.WAIT else "PENDING",
                "exit_price": None,
                "return_pct": None,
                "net_pnl_inr": None,
                "evaluated_at": None,
            },
        }

    def _upsert_entry(
        self, state: Dict[str, Any], signal: SignalOut, data_source: str = ""
    ) -> Dict[str, Any]:
        """Insert or refresh one decision in an already-loaded ledger state."""
        rec = self._build_entry_dict(signal, data_source=data_source)
        sig_id = rec["signal_id"]
        idx = next((i for i, e in enumerate(state["entries"]) if e.get("signal_id") == sig_id), None)
        if idx is not None:
            existing_out = state["entries"][idx].get("realized_outcome")
            if isinstance(existing_out, dict) and existing_out.get("status") not in (None, "PENDING", "SKIPPED_WAIT"):
                rec["realized_outcome"] = existing_out
            state["entries"][idx] = rec
        else:
            state["entries"].insert(0, rec)
        return rec

    def record_decision(self, signal: SignalOut, data_source: str = "") -> Dict[str, Any]:
        """Insert or refresh full decision audit record in persistent ledger."""
        state = self._load()
        rec = self._upsert_entry(state, signal, data_source=data_source)
        self._save(state)
        return rec

    def record_decisions(
        self, signals: List[SignalOut], data_source: str = ""
    ) -> List[Dict[str, Any]]:
        """Record many decisions with one ledger load and one write.

        A scan used to call :meth:`record_decision` per symbol, and each call re-read and
        re-wrote the whole ledger (11 MB, ~2 s), so a 200-symbol scan spent minutes in
        file I/O. The records are identical; only the number of writes changes.
        """
        items = list(signals)
        if not items:
            return []
        state = self._load()
        records = [self._upsert_entry(state, sig, data_source=data_source) for sig in items]
        self._save(state)
        return records

    def record_realized_outcome(
        self,
        signal_id: str,
        exit_price: Optional[float] = None,
        return_pct: Optional[float] = None,
        net_pnl_inr: Optional[float] = None,
        outcome_status: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Attach realized trade/horizon outcome to a logged decision entry."""
        state = self._load()
        entry = next((e for e in state["entries"] if e.get("signal_id") == signal_id), None)
        if entry is None:
            return None

        entry_px = float(entry.get("entry_price") or 0.0)
        act = str(entry.get("action", "WAIT")).upper()
        if return_pct is None and exit_price is not None and entry_px > 0:
            raw_r = ((float(exit_price) / entry_px) - 1.0) * 100.0
            return_pct = round(-raw_r if act == "SELL" else raw_r, 3)

        if outcome_status is None:
            if return_pct is None:
                outcome_status = "PENDING"
            elif return_pct > 0:
                outcome_status = "WIN"
            elif return_pct < 0:
                outcome_status = "LOSS"
            else:
                outcome_status = "FLAT"

        entry["realized_outcome"] = {
            "status": outcome_status,
            "exit_price": round(float(exit_price), 2) if exit_price is not None else None,
            "return_pct": round(float(return_pct), 3) if return_pct is not None else None,
            "net_pnl_inr": round(float(net_pnl_inr), 2) if net_pnl_inr is not None else None,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save(state)
        return entry

    def evaluate_outcomes_against_market(
        self,
        data_engine: Any = None,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, int]:
        """Resolve mature PENDING directional ledger entries against post-decision OHLCV bars."""
        state = self._load()
        resolved = 0
        pending = 0
        bars_cache: Dict[str, pd.DataFrame] = {}
        if df_by_symbol:
            bars_cache = {str(k).upper(): v for k, v in df_by_symbol.items() if v is not None and not v.empty}
        elif data_engine is not None:
            bhav_store = getattr(data_engine, "bhavcopy_store", None)
            if bhav_store is not None and hasattr(bhav_store, "get_batch_dfs"):
                pending_1d_syms = sorted(
                    {
                        str(e["symbol"]).upper()
                        for e in state["entries"]
                        if (e.get("realized_outcome") or {}).get("status") == "PENDING"
                        and e.get("action") in ("BUY", "SELL")
                        and str(e.get("timeframe", "1d")) == "1d"
                    }
                )
                if pending_1d_syms:
                    try:
                        loaded = bhav_store.get_batch_dfs(pending_1d_syms)
                        for k, v in (loaded or {}).items():
                            if v is not None and not v.empty:
                                bars_cache[str(k).upper()] = v
                    except Exception:
                        pass

        for entry in state["entries"]:
            out = entry.get("realized_outcome") or {}
            if out.get("status") != "PENDING" or entry.get("action") not in ("BUY", "SELL"):
                continue
            sym = str(entry["symbol"]).upper()
            df = bars_cache.get(sym)
            if df is None and data_engine is not None:
                tf = str(entry.get("timeframe", "1d"))
                period = "7d" if tf in ("1m", "3m", "5m") else ("1mo" if tf in ("15m", "30m", "1h") else "3mo")
                rep = data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=10)
                df = rep.cleaned_df if rep.passed else None
                if df is not None and not df.empty:
                    bars_cache[sym] = df
            if df is None or df.empty:
                pending += 1
                continue

            ts_str = str(entry.get("data_timestamp") or "")
            try:
                pred_ts = pd.Timestamp(ts_str)
                if isinstance(df.index, pd.DatetimeIndex):
                    if pred_ts.tzinfo is None and df.index.tz is not None:
                        pred_ts = pred_ts.tz_localize(df.index.tz)
                    elif pred_ts.tzinfo is not None and df.index.tz is not None:
                        pred_ts = pred_ts.tz_convert(df.index.tz)
                    after = df[df.index > pred_ts]
                else:
                    after = df[df.index.astype(str) > ts_str]
            except Exception:
                after = df.iloc[0:0]

            hold_bars = _HORIZON_HOLDING_BARS.get(str(entry.get("horizon", "short_term")), 7)
            entry_px = float(entry.get("entry_price") or 0.0)
            stop_px = entry.get("stop_loss")
            t1_px = entry.get("target_1")
            t2_px = entry.get("target_2")
            act = str(entry["action"])
            exit_px: Optional[float] = None
            status = "PENDING"
            tp1_hit = False
            tp2_hit = False
            mfe_pct = 0.0
            mae_pct = 0.0
            bars_held = 0
            exit_date: Optional[str] = None

            window_bars = after.head(hold_bars)
            for idx_ts, bar in window_bars.iterrows():
                bars_held += 1
                hi, lo = float(bar["high"]), float(bar["low"])
                if entry_px > 0:
                    if act == "BUY":
                        fav = ((hi / entry_px) - 1.0) * 100.0
                        adv = ((lo / entry_px) - 1.0) * 100.0
                    else:
                        fav = ((entry_px / hi) - 1.0) * 100.0 if hi > 0 else 0.0
                        fav_lo = ((1.0 - (lo / entry_px))) * 100.0
                        adv_hi = ((1.0 - (hi / entry_px))) * 100.0
                        fav = fav_lo
                        adv = adv_hi
                    mfe_pct = max(mfe_pct, fav)
                    mae_pct = min(mae_pct, adv)

                if act == "BUY":
                    sl_hit = bool(stop_px and lo <= float(stop_px))
                    hit_t1 = bool(t1_px and hi >= float(t1_px))
                    hit_t2 = bool(t2_px and hi >= float(t2_px))
                    if sl_hit:
                        if tp1_hit and t1_px:
                            exit_px = float(t1_px)
                            status = "TARGET_HIT"
                        else:
                            exit_px = float(stop_px)
                            status = "STOP_LOSS"
                        exit_date = str(idx_ts)
                        break
                    if hit_t1:
                        tp1_hit = True
                    if hit_t2:
                        tp2_hit = True
                        exit_px = float(t2_px)
                        status = "TARGET_2"
                        exit_date = str(idx_ts)
                        break
                    if tp1_hit and not t2_px:
                        exit_px = float(t1_px)
                        status = "TARGET_HIT"
                        exit_date = str(idx_ts)
                        break
                else:
                    sl_hit = bool(stop_px and hi >= float(stop_px))
                    hit_t1 = bool(t1_px and lo <= float(t1_px))
                    hit_t2 = bool(t2_px and lo <= float(t2_px))
                    if sl_hit:
                        if tp1_hit and t1_px:
                            exit_px = float(t1_px)
                            status = "TARGET_HIT"
                        else:
                            exit_px = float(stop_px)
                            status = "STOP_LOSS"
                        exit_date = str(idx_ts)
                        break
                    if hit_t1:
                        tp1_hit = True
                    if hit_t2:
                        tp2_hit = True
                        exit_px = float(t2_px)
                        status = "TARGET_2"
                        exit_date = str(idx_ts)
                        break
                    if tp1_hit and not t2_px:
                        exit_px = float(t1_px)
                        status = "TARGET_HIT"
                        exit_date = str(idx_ts)
                        break

            if exit_px is None and tp1_hit and t1_px:
                exit_px = float(t1_px)
                status = "TARGET_HIT"
                exit_date = str(window_bars.index[-1]) if not window_bars.empty else None
            elif exit_px is None and len(after) >= hold_bars:
                last_bar = window_bars.iloc[-1]
                exit_px = float(last_bar["close"])
                status = "TIME_EXIT"
                exit_date = str(window_bars.index[-1])

            if exit_px is not None and entry_px > 0:
                raw_r = ((exit_px / entry_px) - 1.0) * 100.0
                ret_pct = round(-raw_r if act == "SELL" else raw_r, 3)
                first_event = (
                    "TARGET_2" if status == "TARGET_2"
                    else ("TARGET_1" if status == "TARGET_HIT" else status)
                )
                entry["realized_outcome"] = {
                    "status": status,
                    "first_event": first_event,
                    "exit_price": round(exit_px, 2),
                    "exit_date": exit_date,
                    "return_pct": ret_pct,
                    "tp1_hit": tp1_hit,
                    "tp2_hit": tp2_hit,
                    "mfe_pct": round(mfe_pct, 3),
                    "mae_pct": round(mae_pct, 3),
                    "bars_held": bars_held,
                    "net_pnl_inr": None,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                }
                resolved += 1
            else:
                pending += 1

        self._save(state)
        return {"newly_resolved": resolved, "pending_incomplete": pending}

    def evaluate_rolling_auto_disable(self) -> Dict[str, Any]:
        """Compute rolling N-trade PF per strategy; auto-disable any strategy with rolling PF < threshold."""
        settings = get_settings()
        window = max(5, int(settings.STRATEGY_ROLLING_OUTCOME_WINDOW))
        min_pf = float(settings.STRATEGY_MIN_ROLLING_PF)
        enabled = bool(settings.STRATEGY_AUTO_DISABLE_ENABLED)

        state = self._load()
        prev_disabled = set(state.get("disabled_strategies", {}).keys())

        by_strat: Dict[str, List[float]] = {}
        for e in state["entries"]:
            out = e.get("realized_outcome") or {}
            ret = out.get("return_pct")
            strat_id = str(e.get("strategy_id") or e.get("strategy_name") or "")
            if ret is None or not strat_id or str(e.get("action")) not in ("BUY", "SELL"):
                continue
            # Entries are stored newest-first; keep chronological slice up to rolling window
            if len(by_strat.setdefault(strat_id, [])) < window:
                by_strat[strat_id].append(float(ret))

        metrics_map: Dict[str, Any] = {}
        disabled_map: Dict[str, Any] = {}
        newly_disabled: List[str] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for strat_id, rets in by_strat.items():
            n_tr = len(rets)
            wins = [r for r in rets if r > 0]
            losses = [abs(r) for r in rets if r < 0]
            win_sum = float(sum(wins))
            loss_sum = float(sum(losses))
            pf = round(win_sum / loss_sum, 3) if loss_sum > 0 else (99.99 if win_sum > 0 else 0.0)
            p_win = len(wins) / n_tr
            avg_w = float(np.mean(wins)) if wins else 0.0
            avg_l = float(np.mean(losses)) if losses else 0.0
            expectancy = round(p_win * avg_w - (1.0 - p_win) * avg_l, 3)
            win_rate = round(p_win * 100.0, 2)

            should_disable = bool(enabled and n_tr >= window and pf < min_pf)
            metrics_map[strat_id] = {
                "strategy_id": strat_id,
                "rolling_window": window,
                "resolved_trades": n_tr,
                "win_rate_pct": win_rate,
                "rolling_profit_factor": pf,
                "rolling_expectancy_pct": expectancy,
                "auto_disabled": should_disable,
                "evaluated_at": now_iso,
            }
            if should_disable:
                reason = f"Rolling {n_tr}-trade PF={pf:.2f} < {min_pf:.2f} (Expectancy={expectancy:+.2f}%)"
                disabled_map[strat_id] = {
                    "strategy_id": strat_id,
                    "reason": reason,
                    "resolved_trades": n_tr,
                    "rolling_profit_factor": pf,
                    "rolling_expectancy_pct": expectancy,
                    "disabled_at": now_iso,
                }
                if strat_id not in prev_disabled:
                    newly_disabled.append(strat_id)

        state["strategy_rolling_metrics"] = metrics_map
        state["disabled_strategies"] = disabled_map
        state["last_health_check_at"] = now_iso
        self._save(state)
        return {
            "window": window,
            "min_profit_factor": min_pf,
            "strategies_evaluated": len(metrics_map),
            "disabled_count": len(disabled_map),
            "newly_disabled": newly_disabled,
            "disabled_strategies": disabled_map,
            "strategy_metrics": list(metrics_map.values()),
            "evaluated_at": now_iso,
        }

    def is_strategy_disabled(self, strategy_id: str) -> Optional[str]:
        """Return disable reason if strategy is currently auto-disabled, else None."""
        settings = get_settings()
        if not settings.STRATEGY_AUTO_DISABLE_ENABLED:
            return None
        state = self._load()
        rec = (state.get("disabled_strategies") or {}).get(strategy_id)
        return str(rec.get("reason")) if isinstance(rec, dict) else None

    def get_disabled_strategies(self) -> Dict[str, Any]:
        state = self._load()
        return dict(state.get("disabled_strategies") or {})

    def list_entries(self, symbol: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        from app.engines.ml.model_manager import ModelManager

        state = self._load()
        entries = list(state.get("entries") or [])
        if symbol:
            sym_u = symbol.upper()
            entries = [e for e in entries if str(e.get("symbol", "")).upper() == sym_u]
        mm = ModelManager()
        sanitized: List[Dict[str, Any]] = []
        for entry in entries[:limit]:
            if entry.get("ml_probability") is not None and not mm.is_version_production_ready(
                str(entry.get("symbol", "")),
                str(entry.get("horizon", "short_term")),
                entry.get("model_version"),
                entry.get("model_scope"),
            ):
                sanitized.append({**entry, "ml_probability": None})
            else:
                sanitized.append(entry)
        return sanitized

    def get_arbitration_summary(self) -> Dict[str, Any]:
        """Aggregate the arbitration audit already stored on every ledger entry.

        This is the delivered-signal measurement the baseline harness cannot produce:
        it counts how many decisions survived the chain, which stage blocked the rest,
        and how often each stage fired. It reads recorded decisions only; it computes
        no new probability or return.
        """
        state = self._load()
        entries = list(state.get("entries") or [])
        directional = 0
        waits = 0
        audited = 0
        blocked_by_stage: Dict[str, int] = {}
        block_reason_counts: Dict[str, int] = {}
        lifecycle_counts: Dict[str, int] = {}

        for entry in entries:
            arb = entry.get("arbitration") or {}
            if arb:
                audited += 1
            action = str(entry.get("action", "")).upper()
            if action in ("BUY", "SELL"):
                directional += 1
            else:
                waits += 1
            stage = arb.get("blocked_stage")
            if stage:
                blocked_by_stage[str(stage)] = blocked_by_stage.get(str(stage), 0) + 1
            for reason in arb.get("reasons_block") or []:
                key = str(reason).split(":", 1)[0].strip() or "UNKNOWN"
                block_reason_counts[key] = block_reason_counts.get(key, 0) + 1
            lifecycle = arb.get("lifecycle_state")
            if lifecycle:
                lifecycle_counts[str(lifecycle)] = lifecycle_counts.get(str(lifecycle), 0) + 1

        total = directional + waits
        return {
            "total_decisions": total,
            "entries_with_arbitration_audit": audited,
            "delivered_directional": directional,
            "wait_decisions": waits,
            "delivery_rate_pct": round(directional / total * 100.0, 2) if total else 0.0,
            "blocked_by_stage": dict(sorted(blocked_by_stage.items(), key=lambda kv: -kv[1])),
            "block_reason_counts": dict(sorted(block_reason_counts.items(), key=lambda kv: -kv[1])),
            "lifecycle_counts": dict(sorted(lifecycle_counts.items(), key=lambda kv: -kv[1])),
        }

    @staticmethod
    def _aggregate_outcome_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        rets = [float((r.get("realized_outcome") or {}).get("return_pct") or 0.0) for r in rows]
        wins = [x for x in rets if x > 0]
        losses = [abs(x) for x in rets if x < 0]
        win_sum = float(sum(wins))
        loss_sum = float(sum(losses))
        pf = round(win_sum / loss_sum, 3) if loss_sum > 0 else (99.99 if win_sum > 0 else 0.0)
        p_win = len(wins) / n if n else 0.0
        avg_w = float(np.mean(wins)) if wins else 0.0
        avg_l = float(np.mean(losses)) if losses else 0.0
        expectancy = round(p_win * avg_w - (1.0 - p_win) * avg_l, 3)

        brier_terms: List[float] = []
        mfes: List[float] = []
        maes: List[float] = []
        tp1_hits = 0
        tp2_hits = 0
        sl_hits = 0
        time_exits = 0
        for r in rows:
            out = r.get("realized_outcome") or {}
            ret = float(out.get("return_pct") or 0.0)
            y = 1.0 if ret > 0 else 0.0
            prob = r.get("ml_probability")
            if prob is None and r.get("confidence_score") is not None:
                prob = float(r["confidence_score"]) / 100.0
            if prob is not None:
                p_clamped = float(np.clip(float(prob), 0.0, 1.0))
                brier_terms.append((p_clamped - y) ** 2)
            if out.get("mfe_pct") is not None:
                mfes.append(float(out["mfe_pct"]))
            if out.get("mae_pct") is not None:
                maes.append(float(out["mae_pct"]))
            st = str(out.get("status") or "")
            if out.get("tp2_hit") or st == "TARGET_2":
                tp2_hits += 1
            elif out.get("tp1_hit") or st in ("TARGET_HIT", "TARGET_1"):
                tp1_hits += 1
            elif st == "STOP_LOSS":
                sl_hits += 1
            elif st == "TIME_EXIT":
                time_exits += 1

        return {
            "resolved_trades": n,
            "win_rate_pct": round(p_win * 100.0, 2),
            "expectancy_pct": expectancy,
            "profit_factor": pf,
            "brier_score": round(float(np.mean(brier_terms)), 4) if brier_terms else None,
            "avg_mfe_pct": round(float(np.mean(mfes)), 3) if mfes else None,
            "avg_mae_pct": round(float(np.mean(maes)), 3) if maes else None,
            "tp1_hits": tp1_hits,
            "tp2_hits": tp2_hits,
            "stop_loss_hits": sl_hits,
            "time_exits": time_exits,
        }

    @staticmethod
    def _parse_entry_dt(entry: Dict[str, Any]) -> Optional[datetime]:
        out = entry.get("realized_outcome") or {}
        for raw in (out.get("evaluated_at"), entry.get("generated_at"), entry.get("data_timestamp")):
            if not raw:
                continue
            try:
                ts = pd.Timestamp(str(raw))
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                else:
                    ts = ts.tz_convert("UTC")
                return ts.to_pydatetime()
            except Exception:
                continue
        return None

    def compute_rolling_outcome_analytics(
        self,
        windows: tuple[int, ...] = (30, 60),
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Compute rolling 30d/60d win rate, expectancy, and Brier score by strategy/regime and model_version."""
        state = self._load()
        now = datetime.now(timezone.utc)
        resolved_entries = [
            e
            for e in (state.get("entries") or [])
            if e.get("action") in ("BUY", "SELL")
            and (e.get("realized_outcome") or {}).get("status") not in (None, "PENDING")
            and (e.get("realized_outcome") or {}).get("return_pct") is not None
        ]

        windows_out: Dict[str, Any] = {}
        for w_days in windows:
            cutoff = now - timedelta(days=int(w_days))
            in_win: List[Dict[str, Any]] = []
            for e in resolved_entries:
                dt = self._parse_entry_dt(e)
                if dt is None or dt >= cutoff:
                    in_win.append(e)

            by_strat_regime: Dict[tuple[str, str, str], List[Dict[str, Any]]] = {}
            by_model: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
            for e in in_win:
                hor = str(e.get("horizon") or "short_term")
                strat = str(e.get("strategy_name") or e.get("strategy_id") or "UNKNOWN")
                reg = str(e.get("regime") or "UNKNOWN")
                mver = str(e.get("model_version") or "unversioned")
                by_strat_regime.setdefault((hor, strat, reg), []).append(e)
                by_model.setdefault((hor, mver), []).append(e)

            strat_rows = []
            for (hor, strat, reg), rows in sorted(by_strat_regime.items()):
                agg = self._aggregate_outcome_group(rows)
                strat_rows.append(
                    {
                        "horizon": hor,
                        "strategy_name": strat,
                        "regime": reg,
                        **agg,
                    }
                )

            model_rows = []
            for (hor, mver), rows in sorted(by_model.items()):
                agg = self._aggregate_outcome_group(rows)
                model_rows.append(
                    {
                        "horizon": hor,
                        "model_version": mver,
                        **agg,
                    }
                )

            windows_out[f"{int(w_days)}d"] = {
                "window_days": int(w_days),
                "total_resolved": len(in_win),
                "overall": self._aggregate_outcome_group(in_win) if in_win else {"resolved_trades": 0},
                "by_strategy_regime": strat_rows,
                "by_model_version": model_rows,
            }

        result = {
            "computed_at": now.isoformat(),
            "windows": windows_out,
        }
        if persist:
            state["rolling_outcome_analytics"] = result
            self._save(state)
        return result

    def get_strategy_feedback_multiplier(
        self,
        horizon: str,
        strategy_name: str,
        regime: str,
        model_version: Optional[str] = None,
    ) -> tuple[float, str]:
        """Return adaptive ranking multiplier in [0.55, 1.12] from rolling realized outcomes."""
        settings = get_settings()
        if not settings.OUTCOME_FEEDBACK_MULTIPLIER_ENABLED:
            return 1.0, "disabled"
        min_samples = max(1, int(settings.OUTCOME_FEEDBACK_MIN_SAMPLES))

        state = self._load()
        if strategy_name in (state.get("disabled_strategies") or {}):
            return 0.55, "strategy_auto_disabled"

        analytics = state.get("rolling_outcome_analytics")
        if not analytics:
            analytics = self.compute_rolling_outcome_analytics(persist=False)

        windows = analytics.get("windows") or {}
        matched_stat = None
        for w_key in ("30d", "60d"):
            w_data = windows.get(w_key) or {}
            for row in w_data.get("by_strategy_regime") or []:
                if (
                    row.get("horizon") == horizon
                    and row.get("strategy_name") == strategy_name
                    and row.get("regime") == regime
                    and int(row.get("resolved_trades") or 0) >= min_samples
                ):
                    matched_stat = row
                    break
            if matched_stat is not None:
                break

        mult = 1.0
        reason = "neutral"
        if matched_stat is not None:
            wr = float(matched_stat.get("win_rate_pct") or 0.0)
            exp = float(matched_stat.get("expectancy_pct") or 0.0)
            brier = matched_stat.get("brier_score")
            if wr < 35.0 or exp < -0.5:
                mult = 0.70
                reason = f"regime_drift_downweight(wr={wr:.1f}%,exp={exp:+.2f}%)"
            elif brier is not None and float(brier) > 0.30:
                mult = 0.80
                reason = f"brier_drift_downweight(brier={float(brier):.3f})"
            elif wr < 45.0 or exp < 0.0:
                mult = 0.88
                reason = f"soft_downweight(wr={wr:.1f}%,exp={exp:+.2f}%)"
            elif wr >= 60.0 and exp > 1.0:
                mult = 1.10
                reason = f"outperform_boost(wr={wr:.1f}%,exp={exp:+.2f}%)"

        if model_version:
            for w_key in ("30d", "60d"):
                w_data = windows.get(w_key) or {}
                m_row = next(
                    (
                        r
                        for r in (w_data.get("by_model_version") or [])
                        if r.get("horizon") == horizon
                        and r.get("model_version") == model_version
                        and int(r.get("resolved_trades") or 0) >= min_samples
                    ),
                    None,
                )
                if m_row is not None:
                    mb = m_row.get("brier_score")
                    if mb is not None and float(mb) > 0.30:
                        mult *= 0.90
                        reason = f"{reason}+model_brier_penalty({float(mb):.3f})"
                    break

        return round(float(np.clip(mult, 0.55, 1.12)), 3), reason

    def get_strategy_evidence_context(
        self,
        horizon: str,
        strategy_name: str,
        regime: str,
    ) -> tuple[int, Optional[float], Optional[float]]:
        """Return (resolved_sample_size, wilson_ci_low_pct, wilson_ci_high_pct) from ledger analytics."""
        from app.engines.strategies.base import wilson_confidence_interval

        state = self._load()
        analytics = state.get("rolling_outcome_analytics")
        if not analytics:
            analytics = self.compute_rolling_outcome_analytics(persist=False)

        windows = analytics.get("windows") or {}
        for w_key in ("60d", "30d"):
            w_data = windows.get(w_key) or {}
            for row in w_data.get("by_strategy_regime") or []:
                if (
                    row.get("horizon") == horizon
                    and row.get("strategy_name") == strategy_name
                    and row.get("regime") == regime
                ):
                    n = int(row.get("resolved_trades") or 0)
                    if n <= 0:
                        return 0, None, None
                    wr_pct = float(row.get("win_rate_pct") or 0.0)
                    wins = int(round((wr_pct / 100.0) * n))
                    lo, hi = wilson_confidence_interval(wins, n)
                    return n, round(lo, 1), round(hi, 1)
        return 0, None, None

    def check_degradation_and_alert(
        self,
        analytics: Optional[Dict[str, Any]] = None,
        alert_engine: Any = None,
        min_trades: int = 5,
        max_brier: float = 0.28,
        min_win_rate_pct: float = 35.0,
    ) -> Dict[str, Any]:
        """Flag strategy/regime or model_version drift, set retrain_recommended, and emit alert if degraded."""
        if analytics is None:
            analytics = self.compute_rolling_outcome_analytics(persist=True)
        w30 = (analytics.get("windows") or {}).get("30d") or {}

        degraded_strategies: List[Dict[str, Any]] = []
        for row in w30.get("by_strategy_regime") or []:
            n = int(row.get("resolved_trades") or 0)
            if n < min_trades:
                continue
            wr = float(row.get("win_rate_pct") or 0.0)
            exp = float(row.get("expectancy_pct") or 0.0)
            brier = row.get("brier_score")
            if wr < min_win_rate_pct or exp < -0.5 or (brier is not None and float(brier) > max_brier):
                degraded_strategies.append(row)

        degraded_models: List[Dict[str, Any]] = []
        for row in w30.get("by_model_version") or []:
            n = int(row.get("resolved_trades") or 0)
            if n < min_trades:
                continue
            wr = float(row.get("win_rate_pct") or 0.0)
            brier = row.get("brier_score")
            if wr < min_win_rate_pct or (brier is not None and float(brier) > max_brier):
                degraded_models.append(row)

        retrain_recommended = bool(degraded_models or degraded_strategies)
        now_iso = datetime.now(timezone.utc).isoformat()
        report = {
            "retrain_recommended": retrain_recommended,
            "degraded_strategies": degraded_strategies,
            "degraded_models": degraded_models,
            "checked_at": now_iso,
            "thresholds": {
                "min_trades": min_trades,
                "max_brier": max_brier,
                "min_win_rate_pct": min_win_rate_pct,
            },
        }
        state = self._load()
        state["degradation_flags"] = report
        self._save(state)

        if retrain_recommended and alert_engine is not None and hasattr(alert_engine, "record_in_app_event"):
            try:
                alert_engine.record_in_app_event(
                    {
                        "event_type": "MODEL_OR_STRATEGY_DEGRADATION",
                        "severity": "HIGH",
                        "retrain_recommended": True,
                        "degraded_strategy_count": len(degraded_strategies),
                        "degraded_model_count": len(degraded_models),
                        "message": (
                            f"Outcome drift detected: {len(degraded_strategies)} strategy-regime groups, "
                            f"{len(degraded_models)} model versions degraded. Retrain recommended."
                        ),
                        "created_at": now_iso,
                    }
                )
            except Exception:
                pass

        return report

    def get_health_summary(self) -> Dict[str, Any]:
        state = self._load()
        return {
            "total_ledger_entries": len(state.get("entries") or []),
            "disabled_strategies": dict(state.get("disabled_strategies") or {}),
            "strategy_rolling_metrics": list((state.get("strategy_rolling_metrics") or {}).values()),
            "degradation_flags": state.get("degradation_flags"),
            "last_health_check_at": state.get("last_health_check_at"),
            "arbitration": self.get_arbitration_summary(),
        }


_SHARED_DECISION_LEDGER: Optional[SignalDecisionLedgerService] = None


def get_shared_decision_ledger() -> SignalDecisionLedgerService:
    global _SHARED_DECISION_LEDGER
    if _SHARED_DECISION_LEDGER is None:
        _SHARED_DECISION_LEDGER = SignalDecisionLedgerService()
    return _SHARED_DECISION_LEDGER
