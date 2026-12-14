"""Full Signal Decision Ledger & Daily Rolling 30-Trade Strategy Auto-Disable Service."""

from datetime import datetime, timezone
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

    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            return {
                "entries": [],
                "disabled_strategies": {},
                "strategy_rolling_metrics": {},
                "last_health_check_at": None,
            }
        data.setdefault("entries", [])
        data.setdefault("disabled_strategies", {})
        data.setdefault("strategy_rolling_metrics", {})
        data.setdefault("last_health_check_at", None)
        return data

    def _save(self, state: Dict[str, Any]) -> None:
        state["entries"] = list(state.get("entries", []))[:2500]
        self._store.write(state)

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

    def record_decision(self, signal: SignalOut, data_source: str = "") -> Dict[str, Any]:
        """Insert or refresh full decision audit record in persistent ledger."""
        state = self._load()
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
        self._save(state)
        return rec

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
        for entry in state["entries"]:
            out = entry.get("realized_outcome") or {}
            if out.get("status") != "PENDING" or entry.get("action") not in ("BUY", "SELL"):
                continue
            sym = str(entry["symbol"]).upper()
            df = df_by_symbol.get(sym) if df_by_symbol else None
            if df is None and data_engine is not None:
                tf = str(entry.get("timeframe", "1d"))
                period = "7d" if tf in ("1m", "3m", "5m") else ("1mo" if tf in ("15m", "30m", "1h") else "3mo")
                rep = data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=10)
                df = rep.cleaned_df if rep.passed else None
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
            act = str(entry["action"])
            exit_px: Optional[float] = None
            status = "PENDING"

            for _, bar in after.head(hold_bars).iterrows():
                hi, lo = float(bar["high"]), float(bar["low"])
                if act == "BUY":
                    if stop_px and lo <= float(stop_px):
                        exit_px = float(stop_px)
                        status = "STOP_LOSS"
                        break
                    if t1_px and hi >= float(t1_px):
                        exit_px = float(t1_px)
                        status = "TARGET_HIT"
                        break
                else:
                    if stop_px and hi >= float(stop_px):
                        exit_px = float(stop_px)
                        status = "STOP_LOSS"
                        break
                    if t1_px and lo <= float(t1_px):
                        exit_px = float(t1_px)
                        status = "TARGET_HIT"
                        break

            if exit_px is None and len(after) >= hold_bars:
                exit_px = float(after.iloc[hold_bars - 1]["close"])
                status = "TIME_EXIT"

            if exit_px is not None and entry_px > 0:
                raw_r = ((exit_px / entry_px) - 1.0) * 100.0
                ret_pct = round(-raw_r if act == "SELL" else raw_r, 3)
                entry["realized_outcome"] = {
                    "status": status,
                    "exit_price": round(exit_px, 2),
                    "return_pct": ret_pct,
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
        state = self._load()
        entries = list(state.get("entries") or [])
        if symbol:
            sym_u = symbol.upper()
            entries = [e for e in entries if str(e.get("symbol", "")).upper() == sym_u]
        return entries[:limit]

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

    def get_health_summary(self) -> Dict[str, Any]:
        state = self._load()
        return {
            "total_ledger_entries": len(state.get("entries") or []),
            "disabled_strategies": dict(state.get("disabled_strategies") or {}),
            "strategy_rolling_metrics": list((state.get("strategy_rolling_metrics") or {}).values()),
            "last_health_check_at": state.get("last_health_check_at"),
            "arbitration": self.get_arbitration_summary(),
        }


_SHARED_DECISION_LEDGER: Optional[SignalDecisionLedgerService] = None


def get_shared_decision_ledger() -> SignalDecisionLedgerService:
    global _SHARED_DECISION_LEDGER
    if _SHARED_DECISION_LEDGER is None:
        _SHARED_DECISION_LEDGER = SignalDecisionLedgerService()
    return _SHARED_DECISION_LEDGER
