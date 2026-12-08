"""Direction-flip hysteresis: a committed bias cannot be reversed cheaply.

Three independent brakes on flipping LONG <-> SHORT for the same (symbol, horizon):
1. minimum hold time after the bias was first committed,
2. cooldown after the last change,
3. a confidence margin over the currently committed signal.

De-risking to WAIT is never delayed, and flipping is never blocked when there is no prior
commitment. A refused flip emits WAIT for that evaluation (the committed direction is kept
in memory), so a symbol never carries evidence for one side under the other side's label
and can never emit two opposing directional signals at the same time.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from app.schemas.signal import SignalAction

DEFAULT_COOLDOWN_SECONDS = 3600.0
DEFAULT_MIN_HOLD_SECONDS = 1800.0
DEFAULT_FLIP_CONFIDENCE_MARGIN = 8.0

DIRECTIONAL_ACTIONS = (SignalAction.BUY, SignalAction.SELL)


@dataclass
class CommittedSignal:
    """The single direction currently committed for one (symbol, exchange, horizon).

    The committed levels are kept so the lifecycle evaluates stops/targets of the bias that
    is actually live, never of a candidate that was refused by hysteresis.
    """

    action: SignalAction
    confidence: float
    committed_at: datetime
    last_changed_at: datetime
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    target_1: Optional[float] = None
    expires_at: Optional[datetime] = None


@dataclass
class HysteresisDecision:
    allowed: bool
    action: SignalAction
    reason: str
    rule: str  # PASS | WAIT_DEESCALATION | COOLDOWN | MIN_HOLD | FLIP_MARGIN


@dataclass
class HysteresisPolicy:
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    min_hold_seconds: float = DEFAULT_MIN_HOLD_SECONDS
    flip_confidence_margin: float = DEFAULT_FLIP_CONFIDENCE_MARGIN

    def resolve(
        self,
        candidate: SignalAction,
        confidence: float,
        previous: Optional[CommittedSignal] = None,
        now: Optional[datetime] = None,
    ) -> HysteresisDecision:
        ts = now or datetime.now(timezone.utc)

        if candidate == SignalAction.WAIT:
            return HysteresisDecision(
                allowed=True,
                action=SignalAction.WAIT,
                reason="De-risking to WAIT is never delayed by hysteresis.",
                rule="WAIT_DEESCALATION",
            )

        if previous is None or previous.action not in DIRECTIONAL_ACTIONS:
            return HysteresisDecision(
                allowed=True,
                action=candidate,
                reason=f"No committed direction; {candidate.value} is the first signal for this symbol/horizon.",
                rule="PASS",
            )

        if previous.action == candidate:
            return HysteresisDecision(
                allowed=True,
                action=candidate,
                reason=f"Same direction as the committed {candidate.value} signal; no flip required.",
                rule="PASS",
            )

        held_s = (ts - previous.committed_at).total_seconds()
        if held_s < self.min_hold_seconds:
            return HysteresisDecision(
                allowed=False,
                action=SignalAction.WAIT,
                reason=(
                    f"Minimum hold not met: {held_s:.0f}s < {self.min_hold_seconds:.0f}s required before flipping "
                    f"{previous.action.value} -> {candidate.value}; emitting WAIT with {previous.action.value} still committed."
                ),
                rule="MIN_HOLD",
            )

        since_change_s = (ts - previous.last_changed_at).total_seconds()
        if since_change_s < self.cooldown_seconds:
            return HysteresisDecision(
                allowed=False,
                action=SignalAction.WAIT,
                reason=(
                    f"Cooldown active: {since_change_s:.0f}s < {self.cooldown_seconds:.0f}s since the last "
                    f"direction change ({previous.action.value}); refusing flip to {candidate.value}, emitting WAIT."
                ),
                rule="COOLDOWN",
            )

        required = float(previous.confidence) + float(self.flip_confidence_margin)
        if float(confidence) < required:
            return HysteresisDecision(
                allowed=False,
                action=SignalAction.WAIT,
                reason=(
                    f"Flip confidence {float(confidence):.1f} < {required:.1f} required "
                    f"(committed {previous.confidence:.1f} + margin {self.flip_confidence_margin:.1f}); "
                    f"emitting WAIT with {previous.action.value} still committed."
                ),
                rule="FLIP_MARGIN",
            )

        return HysteresisDecision(
            allowed=True,
            action=candidate,
            reason=(
                f"Flip {previous.action.value} -> {candidate.value} accepted after {held_s:.0f}s hold with "
                f"confidence {float(confidence):.1f} >= {required:.1f}."
            ),
            rule="PASS",
        )
