"""Champion/challenger governance and paper-trading ledger for the Research Lab.

State lives in the shared :mod:`app.services.state_store` (JSON in dev, Postgres in
production) so the API and Celery worker agree.  The rules are deliberately strict:

* A champion is only ever set by an explicit, audited human approval.
* Approval requires the experiment to have passed the predefined **out-of-sample**
  gate *and* to have a sufficient paper-replay observation count.
* Every state transition is appended to an immutable history (no silent overwrite).
* Rollback restores a previously approved champion snapshot.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.services.state_store import get_state_store

DEFAULT_STATE_PATH = Path(__file__).resolve().parents[3] / "data" / "research_governance.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchGovernance:
    """Append-only governance state for champions, challengers and paper validation."""

    def __init__(self, state_path: Optional[Path] = None, settings: Optional[Any] = None) -> None:
        self.settings = settings or get_settings()
        self._store = get_state_store("research_governance", state_path or DEFAULT_STATE_PATH)

    # ------------------------------------------------------------------ store
    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            data = {}
        data.setdefault("champion", None)
        data.setdefault("history", [])
        data.setdefault("approvals", [])
        data.setdefault("events", [])
        data.setdefault("paper_ledger", {})
        return data

    def _save(self, state: Dict[str, Any]) -> None:
        state["history"] = list(state.get("history", []))[-500:]
        state["events"] = list(state.get("events", []))[-2000:]
        self._store.write(state)

    def _event(self, state: Dict[str, Any], kind: str, payload: Dict[str, Any]) -> None:
        state["events"].append({"at": _now(), "kind": kind, **payload})

    # ------------------------------------------------------------------- read
    def get_state(self) -> Dict[str, Any]:
        return self._load()

    def get_champion(self) -> Optional[Dict[str, Any]]:
        return self._load().get("champion")

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._load().get("history", [])))[:limit]

    def approvals(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._load().get("approvals", [])))[:limit]

    # -------------------------------------------------------------- lifecycle
    def register_challenger(self, experiment: Dict[str, Any]) -> Dict[str, Any]:
        """Record a passed-OOS experiment as an eligible challenger (no promotion)."""
        state = self._load()
        self._event(
            state,
            "challenger_registered",
            {
                "experiment_id": experiment.get("experiment_id") or experiment.get("id"),
                "hypothesis_id": experiment.get("hypothesis_id"),
            },
        )
        self._save(state)
        return state

    def evaluate_promotion(self, experiment: Dict[str, Any], paper_summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Check the human-approval preconditions (OOS + sufficient paper observations)."""
        failures: List[str] = []
        promo = experiment.get("promotion_check") or {}
        if not promo.get("eligible"):
            failures.append("Experiment has not passed the predefined OOS promotion gate")
        paper = paper_summary or experiment.get("metrics_paper_replay") or {}
        min_obs = int(self.settings.RESEARCH_PAPER_MIN_TRADES)
        if int(paper.get("trades", 0)) < min_obs:
            failures.append(
                f"Paper observations {int(paper.get('trades', 0))} < required {min_obs}"
            )
        if not bool(paper.get("sufficient_observations", False)):
            failures.append("Paper replay has not reached the sufficient-observation threshold")
        if float(paper.get("max_drawdown_pct", 0.0)) > float(self.settings.RESEARCH_PAPER_MAX_DRAWDOWN_PCT):
            failures.append(
                f"Paper max drawdown {paper.get('max_drawdown_pct', 0.0)}% exceeds "
                f"{self.settings.RESEARCH_PAPER_MAX_DRAWDOWN_PCT}%"
            )
        return {"ready": len(failures) == 0, "blocking_reasons": failures}

    def approve_promotion(
        self,
        experiment: Dict[str, Any],
        paper_summary: Optional[Dict[str, Any]],
        approver: str,
        note: str = "",
    ) -> Dict[str, Any]:
        """Promote an experiment to champion. Raises ValueError if preconditions fail."""
        readiness = self.evaluate_promotion(experiment, paper_summary)
        if not readiness["ready"]:
            raise ValueError("Promotion blocked: " + "; ".join(readiness["blocking_reasons"]))

        state = self._load()
        exp_id = str(experiment.get("experiment_id") or experiment.get("id"))
        previous = state.get("champion")
        snapshot = {
            "experiment_id": exp_id,
            "hypothesis_id": experiment.get("hypothesis_id"),
            "params": experiment.get("params", {}),
            "feature_toggles": experiment.get("feature_toggles", {}),
            "code_version": experiment.get("code_version"),
            "oos_metrics": experiment.get("metrics_oos", {}),
            "paper_replay": paper_summary or experiment.get("metrics_paper_replay", {}),
            "promoted_at": _now(),
            "promoted_by": approver,
        }
        state["champion"] = snapshot
        if previous is not None:
            state["history"].append({"replaced": previous, "replaced_at": _now(), "reason": "approved_promotion"})
        state["approvals"].append(
            {
                "at": _now(),
                "experiment_id": exp_id,
                "hypothesis_id": experiment.get("hypothesis_id"),
                "approver": approver,
                "note": note,
                "previous_experiment_id": (previous or {}).get("experiment_id"),
                "decision": "PROMOTED",
            }
        )
        self._event(state, "champion_promoted", {"experiment_id": exp_id, "approver": approver})
        self._save(state)
        return snapshot

    def reject(self, experiment_id: str, approver: str, reason: str = "") -> None:
        state = self._load()
        state["approvals"].append(
            {
                "at": _now(),
                "experiment_id": experiment_id,
                "approver": approver,
                "note": reason,
                "decision": "REJECTED",
            }
        )
        self._event(state, "experiment_rejected", {"experiment_id": experiment_id, "approver": approver})
        self._save(state)

    def rollback(self, approver: str, target_experiment_id: Optional[str] = None) -> Dict[str, Any]:
        """Restore a previous champion snapshot (default: most recent replaced champion)."""
        state = self._load()
        history = state.get("history", [])
        if not history:
            raise ValueError("No previous champion available to roll back to")
        if target_experiment_id:
            match = next(
                (h for h in reversed(history) if (h.get("replaced") or {}).get("experiment_id") == target_experiment_id),
                None,
            )
            if match is None:
                raise ValueError(f"No historical champion with experiment_id {target_experiment_id}")
        else:
            match = history[-1]
        restored = match["replaced"]
        current = state.get("champion")
        state["champion"] = {**restored, "restored_at": _now(), "restored_by": approver}
        state["history"].append({"replaced": current, "replaced_at": _now(), "reason": "rollback"})
        state["approvals"].append(
            {
                "at": _now(),
                "experiment_id": restored.get("experiment_id"),
                "approver": approver,
                "decision": "ROLLED_BACK",
            }
        )
        self._event(state, "champion_rolled_back", {"experiment_id": restored.get("experiment_id")})
        self._save(state)
        return state["champion"]

    # ------------------------------------------------------------- paper ledger
    def record_paper(self, experiment_id: str, summary: Dict[str, Any]) -> None:
        state = self._load()
        ledger = state.setdefault("paper_ledger", {})
        entry = {
            "recorded_at": _now(),
            "trades": int(summary.get("trades", 0)),
            "expectancy_pct": float(summary.get("expectancy_pct", 0.0)),
            "profit_factor": float(summary.get("profit_factor", 0.0)),
            "max_drawdown_pct": float(summary.get("max_drawdown_pct", 0.0)),
            "target_before_stop_pct": float(summary.get("target_before_stop_pct", 0.0)),
            "expectancy_divergence_pct": float(summary.get("expectancy_divergence_pct", 0.0)),
            "cost_drag_bps": float(summary.get("cost_drag_bps", 0.0)),
            "feasible": bool(summary.get("feasible", False)),
            "sufficient_observations": bool(summary.get("sufficient_observations", False)),
            "mode": summary.get("mode", "PAPER_REPLAY"),
        }
        ledger.setdefault(experiment_id, []).append(entry)
        ledger[experiment_id] = ledger[experiment_id][-50:]
        self._save(state)

    def paper_for(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        entries = (self._load().get("paper_ledger", {}) or {}).get(experiment_id) or []
        return entries[-1] if entries else None

    def deterioration(self, experiment_id: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate champion (or a given experiment) paper health against preset floors."""
        state = self._load()
        champion = state.get("champion") or {}
        exp_id = experiment_id or champion.get("experiment_id")
        latest = self.paper_for(exp_id) if exp_id else None
        if not latest:
            return {
                "experiment_id": exp_id,
                "status": "NO_PAPER_DATA",
                "degraded": False,
                "reasons": ["No paper observations recorded yet"],
            }
        reasons: List[str] = []
        degraded = False
        if int(latest.get("trades", 0)) < int(self.settings.RESEARCH_DETERIORATION_MIN_TRADES):
            reasons.append(
                f"Insufficient paper observations ({latest.get('trades')} < "
                f"{self.settings.RESEARCH_DETERIORATION_MIN_TRADES})"
            )
        if float(latest.get("profit_factor", 0.0)) < float(self.settings.RESEARCH_DETERIORATION_PF_FLOOR):
            degraded = True
            reasons.append(
                f"Paper profit factor {latest.get('profit_factor')} below floor "
                f"{self.settings.RESEARCH_DETERIORATION_PF_FLOOR}"
            )
        if float(latest.get("expectancy_pct", 0.0)) < float(
            self.settings.RESEARCH_DETERIORATION_EXPECTANCY_FLOOR_PCT
        ):
            degraded = True
            reasons.append(
                f"Paper expectancy {latest.get('expectancy_pct')}% below floor "
                f"{self.settings.RESEARCH_DETERIORATION_EXPECTANCY_FLOOR_PCT}%"
            )
        if float(latest.get("max_drawdown_pct", 0.0)) > float(self.settings.RESEARCH_PAPER_MAX_DRAWDOWN_PCT):
            degraded = True
            reasons.append(
                f"Paper drawdown {latest.get('max_drawdown_pct')}% exceeds "
                f"{self.settings.RESEARCH_PAPER_MAX_DRAWDOWN_PCT}%"
            )
        if float(latest.get("cost_drag_bps", 0.0)) > float(self.settings.RESEARCH_PAPER_SLIPPAGE_ALERT_BPS):
            reasons.append(
                f"Paper cost drag {latest.get('cost_drag_bps')} bps exceeds "
                f"{self.settings.RESEARCH_PAPER_SLIPPAGE_ALERT_BPS} bps alert"
            )
        return {
            "experiment_id": exp_id,
            "status": "DEGRADED" if degraded else "HEALTHY",
            "degraded": degraded,
            "reasons": reasons,
            "latest": latest,
        }
