"""Research Lab service: bounded experiments, persistence, governance and reports.

Persistence uses the shared :class:`~app.services.state_store.StateStore` so the API,
Celery worker and tests all see the same immutable experiment documents.  A DB-backed
``research_experiments`` table exists for analytics; when a session is supplied the
service also mirrors the record there, but the state store is always authoritative so
the lab works even when Postgres is unavailable.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.engines.research import RESEARCH_CODE_VERSION
from app.engines.research.analyst import ResearchAnalyst
from app.engines.research.catalog import HYPOTHESES, get_hypothesis, list_hypotheses
from app.engines.research.data import ResearchDataset, load_research_datasets
from app.engines.research.governance import ResearchGovernance
from app.engines.research.runner import ResearchRunner
from app.services.state_store import get_state_store

DEFAULT_EXPERIMENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "research_experiments.json"
DEFAULT_CYCLES_PATH = Path(__file__).resolve().parents[2] / "data" / "research_cycles.json"

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "LT", "ITC",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchService:
    """Orchestrates experiments, challenge lifecycle and reporting."""

    def __init__(
        self,
        experiments_path: Optional[Path] = None,
        cycles_path: Optional[Path] = None,
        runner: Optional[ResearchRunner] = None,
        governance: Optional[ResearchGovernance] = None,
        settings: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._exp_store = get_state_store("research_experiments", experiments_path or DEFAULT_EXPERIMENTS_PATH)
        self._cycle_store = get_state_store("research_cycles", cycles_path or DEFAULT_CYCLES_PATH)
        self.governance = governance or ResearchGovernance(settings=self.settings)
        self.runner = runner or ResearchRunner(analyst=ResearchAnalyst(settings=self.settings))

    # ------------------------------------------------------------- experiments
    def _load_experiments(self) -> List[Dict[str, Any]]:
        data = self._exp_store.read()
        if not isinstance(data, dict):
            return []
        items = data.get("experiments", [])
        return [e for e in items if isinstance(e, dict)]

    def _write_experiments(self, experiments: List[Dict[str, Any]]) -> None:
        ordered = sorted(experiments, key=lambda e: e.get("created_at", ""), reverse=True)[:500]
        self._exp_store.write({"experiments": ordered, "updated_at": _now()})

    def save_experiment(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a new immutable experiment document."""
        experiments = self._load_experiments()
        exp_id = str(record.get("experiment_id") or f"exp_{uuid.uuid4().hex[:16]}")
        if any(e.get("experiment_id") == exp_id for e in experiments):
            raise ValueError(f"Experiment {exp_id} already exists; records are immutable")
        record = dict(record)
        record["experiment_id"] = exp_id
        record["created_at"] = record.get("created_at") or _now()
        record["code_version"] = record.get("code_version") or RESEARCH_CODE_VERSION
        experiments.append(record)
        self._write_experiments(experiments)
        return record

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        return next(
            (e for e in self._load_experiments() if e.get("experiment_id") == experiment_id),
            None,
        )

    def list_experiments(
        self,
        status: Optional[str] = None,
        hypothesis_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        items = self._load_experiments()
        if status:
            items = [e for e in items if str(e.get("status", "")).upper() == status.upper()]
        if hypothesis_id:
            items = [e for e in items if e.get("hypothesis_id") == hypothesis_id]
        items = sorted(items, key=lambda e: e.get("created_at", ""), reverse=True)
        return items[: max(1, int(limit))]

    def _update_status(self, experiment_id: str, status: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        experiments = self._load_experiments()
        for exp in experiments:
            if exp.get("experiment_id") == experiment_id:
                exp["status"] = status
                exp["status_updated_at"] = _now()
                if extra:
                    exp.update(extra)
                self._write_experiments(experiments)
                return exp
        raise ValueError(f"Experiment {experiment_id} not found")

    # ------------------------------------------------------------------ runner
    def resolve_symbols(self, symbols: Optional[List[str]]) -> List[str]:
        if symbols:
            source = symbols
        elif self.settings.RESEARCH_CYCLE_SYMBOLS:
            source = [s.strip().upper() for s in self.settings.RESEARCH_CYCLE_SYMBOLS.split(",") if s.strip()]
        else:
            source = list(DEFAULT_SYMBOLS)
        return list(dict.fromkeys(source))[: int(self.settings.RESEARCH_MAX_SYMBOLS_PER_EXPERIMENT)]

    def run_experiment(
        self,
        hypothesis_id: str,
        symbols: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        horizon: Optional[str] = None,
        initial_capital: float = 1_000_000.0,
        persist: bool = True,
    ) -> Dict[str, Any]:
        get_hypothesis(hypothesis_id)  # validate early
        resolved = self.resolve_symbols(symbols)
        dataset: ResearchDataset = load_research_datasets(
            resolved,
            start_date=start_date,
            end_date=end_date,
            max_bars=int(self.settings.RESEARCH_MAX_DATASET_BARS),
            min_bars=int(self.settings.RESEARCH_MIN_BARS_PER_SYMBOL),
        )
        if not dataset.symbols:
            raise ValueError(
                "No usable symbols for this experiment. "
                f"Requested {resolved}; dropped {dataset.dropped_symbols}"
            )
        record = self.runner.run(
            hypothesis_id=hypothesis_id,
            dataset=dataset,
            initial_capital=initial_capital,
            horizon=horizon,
        )
        if not persist:
            return record

        saved = self.save_experiment(record)
        # Record the paper replay observation for the monitor and governance gates.
        self.governance.record_paper(saved["experiment_id"], saved.get("metrics_paper_replay", {}))
        if saved.get("status") == "CHALLENGER":
            self.governance.register_challenger(saved)
        return saved

    def run_cycle(
        self,
        hypothesis_ids: Optional[List[str]] = None,
        symbols: Optional[List[str]] = None,
        initial_capital: float = 1_000_000.0,
    ) -> Dict[str, Any]:
        """Run a bounded scheduled research cycle and persist a cycle report."""
        if not self.settings.RESEARCH_CYCLE_ENABLED:
            return {"status": "DISABLED", "reason": "RESEARCH_CYCLE_ENABLED is false"}

        ids = hypothesis_ids
        if not ids:
            raw = self.settings.RESEARCH_CYCLE_HYPOTHESES or ""
            ids = [h.strip() for h in raw.split(",") if h.strip()]
        ids = [h for h in ids if h in HYPOTHESES][: int(self.settings.RESEARCH_MAX_EXPERIMENTS_PER_CYCLE)]
        if not ids:
            ids = list(HYPOTHESES.keys())[: int(self.settings.RESEARCH_MAX_EXPERIMENTS_PER_CYCLE)]

        started = _now()
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        for hid in ids:
            try:
                exp = self.run_experiment(hid, symbols=symbols, initial_capital=initial_capital)
                results.append(
                    {
                        "hypothesis_id": hid,
                        "experiment_id": exp["experiment_id"],
                        "status": exp["status"],
                        "oos_expectancy_pct": exp.get("metrics_oos", {}).get("expectancy_pct", 0.0),
                        "oos_profit_factor": exp.get("metrics_oos", {}).get("profit_factor", 0.0),
                        "eligible": (exp.get("promotion_check") or {}).get("eligible", False),
                    }
                )
            except Exception as exc:  # failure recovery: one hypothesis must not abort the cycle
                errors.append({"hypothesis_id": hid, "error": str(exc)})

        champion = self.governance.get_champion()
        deterioration = self.governance.deterioration()
        report = {
            "cycle_id": f"cycle_{uuid.uuid4().hex[:12]}",
            "started_at": started,
            "completed_at": _now(),
            "horizon": self.settings.RESEARCH_CYCLE_HORIZON,
            "symbols": self.resolve_symbols(symbols),
            "hypotheses": ids,
            "results": results,
            "errors": errors,
            "champion_experiment_id": (champion or {}).get("experiment_id"),
            "champion_deterioration": deterioration,
            "approval_required": any(r.get("eligible") for r in results),
            "code_version": RESEARCH_CODE_VERSION,
        }
        self._append_cycle(report)
        return report

    def _append_cycle(self, report: Dict[str, Any]) -> None:
        data = self._cycle_store.read()
        cycles = data.get("cycles", []) if isinstance(data, dict) else []
        cycles = [c for c in cycles if isinstance(c, dict)]
        cycles.append(report)
        self._cycle_store.write({"cycles": cycles[-100:], "updated_at": _now()})

    def latest_cycles(self, limit: int = 10) -> List[Dict[str, Any]]:
        data = self._cycle_store.read()
        cycles = data.get("cycles", []) if isinstance(data, dict) else []
        return list(reversed([c for c in cycles if isinstance(c, dict)]))[: max(1, int(limit))]

    # --------------------------------------------------------------- lifecycle
    def promote(self, experiment_id: str, approver: str, note: str = "") -> Dict[str, Any]:
        exp = self.get_experiment(experiment_id)
        if exp is None:
            raise ValueError(f"Experiment {experiment_id} not found")
        paper = self.governance.paper_for(experiment_id) or exp.get("metrics_paper_replay")
        snapshot = self.governance.approve_promotion(exp, paper, approver=approver, note=note)
        updated = self._update_status(
            experiment_id,
            "CHAMPION",
            {"promoted_at": snapshot.get("promoted_at"), "promoted_by": approver},
        )
        return updated

    def reject(self, experiment_id: str, approver: str, reason: str = "") -> Dict[str, Any]:
        exp = self.get_experiment(experiment_id)
        if exp is None:
            raise ValueError(f"Experiment {experiment_id} not found")
        self.governance.reject(experiment_id, approver=approver, reason=reason)
        return self._update_status(experiment_id, "REJECTED", {"rejection_reason": reason})

    def rollback(self, approver: str, target_experiment_id: Optional[str] = None) -> Dict[str, Any]:
        current = self.governance.get_champion()
        restored = self.governance.rollback(approver=approver, target_experiment_id=target_experiment_id)
        if current and current.get("experiment_id") != restored.get("experiment_id"):
            try:
                self._update_status(current["experiment_id"], "CHALLENGER", {"rolled_back_at": _now()})
            except ValueError:
                pass
        try:
            self._update_status(restored["experiment_id"], "CHAMPION", {"restored_at": _now()})
        except ValueError:
            pass
        return restored

    # ----------------------------------------------------------------- reporting
    def leaderboard(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Rank experiments by out-of-sample quality only (never in-sample)."""
        rows: List[Dict[str, Any]] = []
        for exp in self._load_experiments():
            oos = exp.get("metrics_oos", {}) or {}
            acc = exp.get("acceptance", {}) or {}
            rows.append(
                {
                    "experiment_id": exp.get("experiment_id"),
                    "hypothesis_id": exp.get("hypothesis_id"),
                    "category": exp.get("category"),
                    "status": exp.get("status"),
                    "oos_trades": int(oos.get("trades", 0)),
                    "oos_expectancy_pct": float(oos.get("expectancy_pct", 0.0)),
                    "oos_profit_factor": float(oos.get("profit_factor", 0.0)),
                    "oos_max_drawdown_pct": float(oos.get("max_drawdown_pct", 0.0)),
                    "composite_score": float(acc.get("composite_validation_score", 0.0)),
                    "eligible": bool((exp.get("promotion_check") or {}).get("eligible", False)),
                    "created_at": exp.get("created_at"),
                }
            )
        rows.sort(
            key=lambda r: (r["eligible"], r["composite_score"], r["oos_expectancy_pct"]),
            reverse=True,
        )
        return rows[: max(1, int(limit))]

    def paper_monitor(self) -> Dict[str, Any]:
        champion = self.governance.get_champion()
        rows: List[Dict[str, Any]] = []
        for exp in self._load_experiments():
            latest = self.governance.paper_for(exp["experiment_id"]) or exp.get("metrics_paper_replay")
            if not latest:
                continue
            rows.append(
                {
                    "experiment_id": exp["experiment_id"],
                    "hypothesis_id": exp.get("hypothesis_id"),
                    "status": exp.get("status"),
                    "mode": latest.get("mode", "PAPER_REPLAY"),
                    **{k: latest.get(k) for k in (
                        "trades", "expectancy_pct", "profit_factor", "max_drawdown_pct",
                        "target_before_stop_pct", "expectancy_divergence_pct", "cost_drag_bps",
                        "feasible", "sufficient_observations",
                    )},
                }
            )
        rows.sort(key=lambda r: str(r.get("hypothesis_id")))
        return {
            "champion": champion,
            "deterioration": self.governance.deterioration((champion or {}).get("experiment_id")),
            "rows": rows,
            "mode_note": (
                "PAPER_REPLAY = held-out forward-slice simulation through the causal engine. "
                "It is not live trading and is kept separate from production results."
            ),
        }

    def model_health(self) -> Dict[str, Any]:
        from app.engines.data_ingestion.bhavcopy_sync import get_shared_bhavcopy_store

        try:
            summary = get_shared_bhavcopy_store().get_synced_summary()
        except Exception as exc:
            summary = {"error": str(exc)}
        analyst = ResearchAnalyst(settings=self.settings)
        return {
            "code_version": RESEARCH_CODE_VERSION,
            "llm_enabled": analyst.enabled(),
            "llm_provider": self.settings.RESEARCH_LLM_PROVIDER if analyst.enabled() else "deterministic",
            "llm_model": self.settings.RESEARCH_LLM_MODEL if analyst.enabled() else None,
            "dataset": summary,
            "cycle_enabled": bool(self.settings.RESEARCH_CYCLE_ENABLED),
            "research_enabled": bool(self.settings.RESEARCH_ENABLED),
        }

    def overview(self) -> Dict[str, Any]:
        experiments = self._load_experiments()
        counts: Dict[str, int] = {}
        for exp in experiments:
            key = str(exp.get("status", "UNKNOWN")).upper()
            counts[key] = counts.get(key, 0) + 1
        champion = self.governance.get_champion()
        cycles = self.latest_cycles(limit=1)
        return {
            "research_enabled": bool(self.settings.RESEARCH_ENABLED),
            "cycle_enabled": bool(self.settings.RESEARCH_CYCLE_ENABLED),
            "champion": champion,
            "counts": counts,
            "total_experiments": len(experiments),
            "eligible_waiting_approval": counts.get("CHALLENGER", 0),
            "recent_experiments": sorted(
                experiments, key=lambda e: e.get("created_at", ""), reverse=True
            )[:10],
            "leaderboard": self.leaderboard(limit=10),
            "latest_cycle": cycles[0] if cycles else None,
            "hypotheses": list_hypotheses(),
            "paper_monitor": self.paper_monitor(),
            "model_health": self.model_health(),
        }

    def report_text(self) -> str:
        """Deterministic markdown report for the latest state (no invented numbers)."""
        overview = self.overview()
        lines = [
            "# Research Lab Report",
            "",
            f"Generated: {_now()}",
            f"Code version: {RESEARCH_CODE_VERSION}",
            "",
            "## Champion",
        ]
        champ = overview.get("champion")
        if champ:
            oos = champ.get("oos_metrics", {}) or {}
            lines += [
                f"- Experiment: {champ.get('experiment_id')} ({champ.get('hypothesis_id')})",
                f"- OOS expectancy: {oos.get('expectancy_pct', 0.0):+.2f}% across {int(oos.get('trades', 0))} trades",
                f"- OOS profit factor: {oos.get('profit_factor', 0.0):.2f}",
                f"- Promoted: {champ.get('promoted_at')} by {champ.get('promoted_by')}",
            ]
        else:
            lines.append("- No champion promoted. The live configuration is unchanged.")
        lines += ["", "## Experiments"]
        for row in overview.get("leaderboard", []):
            verdict = "ELIGIBLE" if row["eligible"] else "rejected"
            lines.append(
                f"- {row['hypothesis_id']} [{row['status']}] {verdict}: "
                f"OOS {row['oos_expectancy_pct']:+.2f}% / PF {row['oos_profit_factor']:.2f} / "
                f"DD {row['oos_max_drawdown_pct']:.2f}% ({row['oos_trades']} trades)"
            )
        lines += ["", "## Paper monitor", overview["paper_monitor"].get("mode_note", "")]
        for row in overview["paper_monitor"].get("rows", []):
            lines.append(
                f"- {row.get('hypothesis_id')} [{row.get('status')}] {row.get('mode')}: "
                f"{row.get('trades', 0)} trades, expectancy {float(row.get('expectancy_pct') or 0.0):+.2f}%, "
                f"PF {float(row.get('profit_factor') or 0.0):.2f}, "
                f"target-first {float(row.get('target_before_stop_pct') or 0.0):.0f}%, "
                f"sufficient={'yes' if row.get('sufficient_observations') else 'no'}"
            )
        det = overview["paper_monitor"].get("deterioration", {})
        if overview.get("champion"):
            lines.append(f"- Champion health: {det.get('status')} {det.get('reasons', [])}")
        else:
            lines.append("- Champion health: n/a — no champion promoted; live configuration retained")

        health = overview.get("model_health", {})
        dataset = health.get("dataset", {}) if isinstance(health.get("dataset"), dict) else {}
        lines += [
            "",
            "## Data & methodology constraints",
            f"- Dataset: {dataset.get('total_bars', '—')} EOD bars across "
            f"{dataset.get('trading_days_synced', '—')} trading days "
            f"({dataset.get('earliest_trade_date', '—')} → {dataset.get('latest_trade_date', '—')}).",
            "- Chronological train → out-of-sample → paper replay split; parameter search is capped and "
            "performed on the train slice only.",
            "- Short history limits walk-forward depth and out-of-sample trade counts; insufficient "
            "samples are reported, never padded or manufactured.",
            "",
            "> Research only. No live orders, no automatic promotion, no profitability guarantee.",
        ]
        return "\n".join(lines)


_shared_service: Optional[ResearchService] = None


def get_shared_research_service() -> ResearchService:
    global _shared_service
    if _shared_service is None:
        _shared_service = ResearchService()
    return _shared_service


def reset_shared_research_service() -> None:
    global _shared_service
    _shared_service = None
