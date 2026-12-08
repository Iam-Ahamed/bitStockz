"""Phase 2 arbitration layer: exactly ONE adjudicated signal per (symbol, horizon).

The chain runs strictly top-down (data quality -> regime -> HTF bias -> setup -> trigger
-> risk gate -> ML veto -> level ownership). The first failing stage blocks the trade and
later stages are not evaluated, so a lower layer can never upgrade a decision made above it.
Hysteresis then prevents direction flips that are too cheap, and the lifecycle tracker owns
the NEW -> TRIGGERED -> ACTIVE -> TARGET_HIT|STOP_HIT|EXPIRED|INVALIDATED transitions.
"""

from app.engines.arbitration.arbiter import ArbitrationResult, SignalArbiter, get_shared_arbiter
from app.engines.arbitration.chain import (
    STAGE_ORDER,
    ArbitrationChain,
    ArbitrationContext,
    ChainResult,
)
from app.engines.arbitration.hysteresis import (
    CommittedSignal,
    HysteresisDecision,
    HysteresisPolicy,
)
from app.engines.arbitration.lifecycle import (
    TERMINAL_STATES,
    LifecycleTracker,
    SignalLifecycleState,
)

__all__ = [
    "STAGE_ORDER",
    "TERMINAL_STATES",
    "ArbitrationChain",
    "ArbitrationContext",
    "ArbitrationResult",
    "ChainResult",
    "CommittedSignal",
    "HysteresisDecision",
    "HysteresisPolicy",
    "LifecycleTracker",
    "SignalArbiter",
    "SignalLifecycleState",
    "get_shared_arbiter",
]
