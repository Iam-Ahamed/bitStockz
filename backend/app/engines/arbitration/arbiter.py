"""The single adjudicator: one final signal per (symbol, exchange, horizon).

``SignalArbiter`` runs the stage chain, applies direction hysteresis, advances the signal
lifecycle and owns the committed-direction map. It serialises on a lock and keeps at most one
committed direction per key, so two opposing directional signals can never coexist for the
same symbol and horizon.
"""

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.arbitration.chain import (
    ArbitrationChain,
    ArbitrationContext,
    ChainResult,
)
from app.engines.arbitration.hysteresis import (
    DIRECTIONAL_ACTIONS,
    CommittedSignal,
    HysteresisDecision,
    HysteresisPolicy,
)
from app.engines.arbitration.lifecycle import (
    TERMINAL_STATES,
    LifecycleTracker,
    SignalLifecycleState,
)
from app.schemas.signal import SignalAction

logger = get_logger(__name__)

_STATE_DOMAIN = "arbiter_state"


@dataclass
class ArbitrationResult:
    """Outcome of adjudicating one (symbol, horizon) decision."""

    action: SignalAction
    reasons_pass: List[str]
    reasons_block: List[str]
    stage_trace: List[Dict[str, Any]]
    lifecycle_state: str
    strategy_name: Optional[str] = None
    blocked_stage: Optional[str] = None
    hysteresis_rule: str = "PASS"


class SignalArbiter:
    """Turns computed evidence into at most one directional signal per (symbol, horizon)."""

    def __init__(
        self,
        chain: Optional[ArbitrationChain] = None,
        policy: Optional[HysteresisPolicy] = None,
        tracker: Optional[LifecycleTracker] = None,
        state_store: Any = None,
    ) -> None:
        settings = get_settings()
        self.chain = chain or ArbitrationChain()
        self.policy = policy or HysteresisPolicy(
            cooldown_seconds=float(settings.HYSTERESIS_COOLDOWN_SECONDS),
            min_hold_seconds=float(settings.HYSTERESIS_MIN_HOLD_SECONDS),
            flip_confidence_margin=float(settings.HYSTERESIS_FLIP_CONFIDENCE_MARGIN),
        )
        self.tracker = tracker or LifecycleTracker()
        self._lock = threading.RLock()
        self._committed: Dict[str, CommittedSignal] = {}
        self._lifecycle: Dict[str, SignalLifecycleState] = {}
        self._hydrated = False
        self._dirty = False
        # Direction memory is shared state: without it the API and Celery workers each
        # keep their own hysteresis view and can disagree about a symbol's bias.
        self._store = state_store
        if self._store is None and (settings.ARBITER_STATE_BACKEND or "json").lower() != "off":
            try:
                from app.services.state_store import get_state_store

                self._store = get_state_store(
                    _STATE_DOMAIN,
                    Path(__file__).resolve().parents[3] / "data" / "arbiter_state.json",
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("arbiter_state_store_unavailable", error=str(exc))
                self._store = None

    # ------------------------------------------------------------ shared state

    @staticmethod
    def _iso(dt: Optional[datetime]) -> Optional[str]:
        return dt.isoformat() if dt is not None else None

    @staticmethod
    def _parse_dt(raw: Any) -> Optional[datetime]:
        if not raw:
            return None
        try:
            return datetime.fromisoformat(str(raw))
        except Exception:
            return None

    def _hydrate(self) -> None:
        """Load committed directions once per process (Postgres/JSON via StateStore)."""
        if self._hydrated or self._store is None:
            self._hydrated = True
            return
        try:
            payload = self._store.read() or {}
        except Exception as exc:
            logger.debug("arbiter_state_read_skipped", error=str(exc))
            self._hydrated = True
            return
        for key, rec in (payload.get("committed") or {}).items():
            try:
                action = SignalAction(str(rec.get("action")))
            except Exception:
                continue
            self._committed[key] = CommittedSignal(
                action=action,
                confidence=float(rec.get("confidence") or 0.0),
                committed_at=self._parse_dt(rec.get("committed_at")) or datetime.now(timezone.utc),
                last_changed_at=self._parse_dt(rec.get("last_changed_at")) or datetime.now(timezone.utc),
                entry_price=rec.get("entry_price"),
                stop_loss=rec.get("stop_loss"),
                target_1=rec.get("target_1"),
                expires_at=self._parse_dt(rec.get("expires_at")),
            )
        for key, raw_state in (payload.get("lifecycle") or {}).items():
            try:
                self._lifecycle[key] = SignalLifecycleState(str(raw_state))
            except Exception:
                continue
        self._hydrated = True

    def _persist(self) -> None:
        """Write direction memory back through the shared store (best effort)."""
        if self._store is None or not self._dirty:
            return
        self._dirty = False
        try:
            self._store.write(
                {
                    "committed": {
                        k: {
                            "action": v.action.value,
                            "confidence": v.confidence,
                            "committed_at": self._iso(v.committed_at),
                            "last_changed_at": self._iso(v.last_changed_at),
                            "entry_price": v.entry_price,
                            "stop_loss": v.stop_loss,
                            "target_1": v.target_1,
                            "expires_at": self._iso(v.expires_at),
                        }
                        for k, v in self._committed.items()
                    },
                    "lifecycle": {k: v.value for k, v in self._lifecycle.items()},
                }
            )
        except Exception as exc:
            logger.debug("arbiter_state_write_skipped", error=str(exc))

    @staticmethod
    def key(symbol: str, exchange: str, horizon: str) -> str:
        return f"{(exchange or 'NSE').upper()}:{(symbol or '').upper()}:{(horizon or '').lower()}"

    def arbitrate(
        self,
        *,
        symbol: str,
        exchange: str,
        horizon: str,
        candidate_action: SignalAction,
        confidence: float,
        regime: str,
        htf_bias: str,
        signal: Any,
        setup: Optional[Dict[str, Any]] = None,
        technical: Optional[Dict[str, Any]] = None,
        ml: Optional[Dict[str, Any]] = None,
        is_stale: Optional[bool] = None,
        price: Optional[float] = None,
        now: Optional[datetime] = None,
        persist: bool = True,
    ) -> ArbitrationResult:
        """Adjudicate one decision and stamp the passing/blocking audit onto ``signal``.

        ``persist=False`` keeps the new direction memory in RAM and leaves it dirty, so a
        scan can write the whole map once with :meth:`flush` instead of once per symbol.
        """
        ts = now or datetime.now(timezone.utc)
        key = self.key(symbol, exchange, horizon)
        stale = bool(getattr(signal, "is_stale", False)) if is_stale is None else bool(is_stale)
        px = price if price is not None else float(getattr(signal.risk_plan, "entry_price", 0.0) or 0.0)

        with self._lock:
            self._hydrate()
            chain_res: ChainResult = self.chain.evaluate(
                ArbitrationContext(
                    symbol=symbol.upper(),
                    horizon=horizon,
                    regime=regime,
                    htf_bias=htf_bias,
                    candidate_action=candidate_action,
                    signal=signal,
                    setup=setup,
                    technical=dict(technical or {}),
                    ml=dict(ml or {}),
                    is_stale=stale,
                )
            )

            previous = self._committed.get(key)
            hyst: HysteresisDecision = self.policy.resolve(chain_res.action, confidence, previous, ts)
            final_action = hyst.action

            reasons_pass = list(chain_res.reasons_pass)
            reasons_block = list(chain_res.reasons_block)
            if hyst.allowed and chain_res.action == final_action:
                reasons_pass.append(f"HYSTERESIS: {hyst.reason}")
            elif not hyst.allowed:
                reasons_block.append(f"HYSTERESIS: {hyst.reason}")

            # The chain blocking the direction already committed retires that commitment.
            committed_retired = (
                chain_res.blocked_at is not None
                and previous is not None
                and previous.action in DIRECTIONAL_ACTIONS
                and candidate_action == previous.action
            )
            if committed_retired:
                reasons_block.append(
                    f"LIFECYCLE: committed {previous.action.value} invalidated by the {chain_res.blocked_at} stage."
                )

            stage_trace = list(chain_res.stage_trace)
            stage_trace.append(
                {
                    "stage": "HYSTERESIS",
                    "passed": bool(hyst.allowed),
                    "skipped": False,
                    "detail": hyst.reason,
                }
            )

            implicated = previous.action if previous is not None else None
            direction = (
                "BULLISH"
                if final_action == SignalAction.BUY
                else "BEARISH"
                if final_action == SignalAction.SELL
                else ("BULLISH" if implicated == SignalAction.BUY else "BEARISH" if implicated == SignalAction.SELL else None)
            )
            # An accepted direction starts a NEW cycle (the previous bias is retired); only a
            # blocked/retired commitment is invalidated in place.
            fresh_start = final_action in DIRECTIONAL_ACTIONS and (
                previous is None or previous.action != final_action
            )
            opposing = bool(committed_retired) and final_action == SignalAction.WAIT

            plan = getattr(signal, "risk_plan", None)
            # The lifecycle must judge whichever bias is actually live: a candidate refused by
            # hysteresis must never be priced against the still-committed signal's levels.
            live = (
                previous
                if (final_action == SignalAction.WAIT and previous is not None and previous.action in DIRECTIONAL_ACTIONS)
                else None
            )
            state = self.tracker.advance(
                None if fresh_start else self._lifecycle.get(key),
                direction=direction,
                price=px,
                entry=(live.entry_price if live else getattr(plan, "entry_price", None)),
                stop=(live.stop_loss if live else getattr(plan, "stop_loss", None)),
                target_1=(live.target_1 if live else getattr(plan, "target_1", None)),
                now=ts,
                expires_at=(live.expires_at if live else getattr(signal, "expires_at", None)),
                opposing=opposing,
            )

            # --- Stamp the single adjudicated outcome onto the payload ---
            signal.action = final_action
            signal.reasons_pass = reasons_pass
            signal.reasons_block = reasons_block
            signal.stage_trace = stage_trace
            signal.lifecycle_state = state.value
            history = list(getattr(signal, "lifecycle_history", []) or [])
            if not history or history[-1] != state.value:
                history.append(state.value)
            signal.lifecycle_history = history

            if final_action == SignalAction.WAIT and reasons_block:
                signal.blocking_reasons = list(
                    dict.fromkeys(list(getattr(signal, "blocking_reasons", []) or []) + reasons_block)
                )

            if final_action == SignalAction.WAIT and plan is not None:
                # The risk plan keeps only its own risk-gate reasons. Block reasons stay in
                # reasons_block, so no screen prints the same sentence from two fields.
                plan.approved = False

            # --- Commit exactly one direction for this key ---
            self._dirty = True
            if final_action in DIRECTIONAL_ACTIONS:
                same_bias = previous is not None and previous.action == final_action
                self._committed[key] = CommittedSignal(
                    action=final_action,
                    confidence=float(confidence),
                    committed_at=previous.committed_at if same_bias else ts,
                    last_changed_at=previous.last_changed_at if same_bias else ts,
                    entry_price=getattr(plan, "entry_price", None),
                    stop_loss=getattr(plan, "stop_loss", None),
                    target_1=getattr(plan, "target_1", None),
                    expires_at=getattr(signal, "expires_at", None),
                )
            elif committed_retired:
                self._committed.pop(key, None)
            elif previous is None:
                self._committed[key] = CommittedSignal(
                    action=SignalAction.WAIT,
                    confidence=float(confidence),
                    committed_at=ts,
                    last_changed_at=ts,
                )

            if state in TERMINAL_STATES:
                self._lifecycle[key] = state
                self._committed.pop(key, None)
            else:
                self._lifecycle[key] = state

            if persist:
                self._persist()
            return ArbitrationResult(
                action=final_action,
                reasons_pass=reasons_pass,
                reasons_block=reasons_block,
                stage_trace=stage_trace,
                lifecycle_state=state.value,
                strategy_name=str((setup or {}).get("strategy_name") or "") or None,
                blocked_stage=chain_res.blocked_at,
                hysteresis_rule=hyst.rule,
            )

    def flush(self) -> None:
        """Write direction memory that was kept in RAM by ``arbitrate(persist=False)``."""
        with self._lock:
            self._persist()

    def committed_signals(self) -> Dict[str, str]:
        """Snapshot of the committed action per key (test/diagnostic surface)."""
        with self._lock:
            return {k: v.action.value for k, v in self._committed.items()}

    def reset(self) -> None:
        """Forget all committed directions and lifecycle states (fresh session)."""
        with self._lock:
            self._committed.clear()
            self._lifecycle.clear()
            self._dirty = True
            self._persist()


_shared_arbiter: Optional[SignalArbiter] = None
_shared_arbiter_lock = threading.Lock()


def get_shared_arbiter() -> SignalArbiter:
    """Process-wide arbiter so the API, screener and workers share one direction memory."""
    global _shared_arbiter
    with _shared_arbiter_lock:
        if _shared_arbiter is None:
            _shared_arbiter = SignalArbiter()
        return _shared_arbiter
