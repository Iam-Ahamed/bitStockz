"""Signal lifecycle: NEW -> TRIGGERED -> ACTIVE -> TARGET_HIT | STOP_HIT | EXPIRED | INVALIDATED.

Terminal states are absorbing: a signal that hit its stop or was invalidated can never be
revived by a later evaluation. Transitions are validated explicitly (never ``assert``) so an
illegal jump raises instead of silently producing an unmodelled state.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, FrozenSet, Optional

from app.schemas.signal import SignalAction


class SignalLifecycleState(str, Enum):
    NEW = "NEW"
    TRIGGERED = "TRIGGERED"
    ACTIVE = "ACTIVE"
    TARGET_HIT = "TARGET_HIT"
    STOP_HIT = "STOP_HIT"
    EXPIRED = "EXPIRED"
    INVALIDATED = "INVALIDATED"


TERMINAL_STATES: FrozenSet[SignalLifecycleState] = frozenset(
    {
        SignalLifecycleState.TARGET_HIT,
        SignalLifecycleState.STOP_HIT,
        SignalLifecycleState.EXPIRED,
        SignalLifecycleState.INVALIDATED,
    }
)

ALLOWED_TRANSITIONS: Dict[SignalLifecycleState, FrozenSet[SignalLifecycleState]] = {
    SignalLifecycleState.NEW: frozenset(
        {
            SignalLifecycleState.TRIGGERED,
            SignalLifecycleState.EXPIRED,
            SignalLifecycleState.INVALIDATED,
        }
    ),
    SignalLifecycleState.TRIGGERED: frozenset(
        {
            SignalLifecycleState.ACTIVE,
            SignalLifecycleState.TARGET_HIT,
            SignalLifecycleState.STOP_HIT,
            SignalLifecycleState.EXPIRED,
            SignalLifecycleState.INVALIDATED,
        }
    ),
    SignalLifecycleState.ACTIVE: frozenset(
        {
            SignalLifecycleState.TARGET_HIT,
            SignalLifecycleState.STOP_HIT,
            SignalLifecycleState.EXPIRED,
            SignalLifecycleState.INVALIDATED,
        }
    ),
    SignalLifecycleState.TARGET_HIT: frozenset(),
    SignalLifecycleState.STOP_HIT: frozenset(),
    SignalLifecycleState.EXPIRED: frozenset(),
    SignalLifecycleState.INVALIDATED: frozenset(),
}


def validate_transition(current: SignalLifecycleState, nxt: SignalLifecycleState) -> None:
    """Raise if a lifecycle transition is not modelled (replaces a silent production assert)."""
    if current == nxt:
        return
    if nxt not in ALLOWED_TRANSITIONS[current]:
        raise ValueError(f"Illegal signal lifecycle transition {current.value} -> {nxt.value}")


@dataclass
class LifecycleTracker:
    """Derives the next lifecycle state from price facts at bar close."""

    def advance(
        self,
        state: Optional[SignalLifecycleState],
        *,
        direction: Optional[str],
        price: Optional[float],
        entry: Optional[float],
        stop: Optional[float],
        target_1: Optional[float],
        now: datetime,
        expires_at: Optional[datetime] = None,
        opposing: bool = False,
    ) -> SignalLifecycleState:
        """Return the next lifecycle state; terminal states are never left."""
        cur = SignalLifecycleState(state) if state is not None else SignalLifecycleState.NEW
        if cur in TERMINAL_STATES:
            return cur

        px = float(price) if price is not None else None
        is_long = str(direction or "").upper() in (SignalAction.BUY.value, "LONG", "BULLISH")
        is_short = str(direction or "").upper() in (SignalAction.SELL.value, "SHORT", "BEARISH")

        # 1. Promotion. NEW becomes TRIGGERED only once price traded through the trigger.
        if cur is SignalLifecycleState.NEW and px is not None and entry:
            triggered = (is_long and px >= float(entry)) or (is_short and px <= float(entry))
            if triggered:
                cur = SignalLifecycleState.TRIGGERED
        if cur is SignalLifecycleState.TRIGGERED:
            cur = SignalLifecycleState.ACTIVE

        # 2. Exits. Invalidation beats stops/targets, and stops beat targets (conservative).
        #    Only a live position can hit a stop or a target: an untriggered NEW signal has no
        #    position yet, so price beyond its stop is not a stop-out (it can only expire or be
        #    invalidated). Without this guard NEW -> STOP_HIT raised on a legal market path.
        live = cur in (SignalLifecycleState.TRIGGERED, SignalLifecycleState.ACTIVE)
        if opposing:
            nxt = SignalLifecycleState.INVALIDATED
        elif live and px is not None and stop and (
            (is_long and px <= float(stop)) or (is_short and px >= float(stop))
        ):
            nxt = SignalLifecycleState.STOP_HIT
        elif live and px is not None and target_1 and (
            (is_long and px >= float(target_1)) or (is_short and px <= float(target_1))
        ):
            nxt = SignalLifecycleState.TARGET_HIT
        elif expires_at is not None and now >= expires_at:
            nxt = SignalLifecycleState.EXPIRED
        else:
            nxt = cur

        validate_transition(cur, nxt)
        return nxt
