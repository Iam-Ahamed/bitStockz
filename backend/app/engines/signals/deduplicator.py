"""Signal Duplicate Control tracking Signal IDs, expiry, invalidation & alert suppression."""

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from app.schemas.signal import HorizonType, SignalAction


@dataclass
class TrackedSignalState:
    signal_id: str
    setup_key: str
    symbol: str
    exchange: str
    strategy_name: str
    direction: str
    horizon: str
    entry_price: float
    stop_loss: Optional[float]
    invalidation_condition: str
    created_at: datetime
    last_updated: datetime
    expires_at: datetime
    status: str  # ACTIVE | EXPIRED | INVALIDATED | WAIT


class SignalDuplicateController:
    """Prevents repeated identical alerts while tracking lifecycle, expiry & invalidation."""

    HORIZON_TTL = {
        HorizonType.SCALPING.value: timedelta(minutes=45),
        HorizonType.INTRADAY.value: timedelta(hours=5),
        HorizonType.SHORT_TERM.value: timedelta(days=7),
        HorizonType.SWING.value: timedelta(days=45),
    }

    def __init__(self) -> None:
        self._active_by_key: Dict[str, TrackedSignalState] = {}

    @staticmethod
    def _build_key(symbol: str, exchange: str, strategy_name: str, direction: str, horizon: str) -> str:
        return f"{exchange.upper()}:{symbol.upper()}:{horizon}:{strategy_name}:{direction}"

    @staticmethod
    def _build_signal_id(setup_key: str, created_at: datetime) -> str:
        digest = hashlib.sha1(f"{setup_key}:{created_at.strftime('%Y%m%d%H')}".encode("utf-8")).hexdigest()[:8].upper()
        parts = setup_key.split(":")
        sym = parts[1][:6]
        hor = parts[2][:2].upper()
        return f"SIG-{sym}-{hor}-{digest}"

    @staticmethod
    def _is_price_invalidated(action: str, last_price: float, stop_loss: Optional[float]) -> bool:
        if stop_loss is None or stop_loss <= 0:
            return False
        if action == "BUY" and last_price <= stop_loss:
            return True
        if action == "SELL" and last_price >= stop_loss:
            return True
        return False

    def register_or_deduplicate(
        self,
        symbol: str,
        exchange: str,
        strategy_name: str,
        action: SignalAction,
        horizon: HorizonType,
        entry_price: float,
        stop_loss: Optional[float],
        invalidation_condition: str,
        now: Optional[datetime] = None,
    ) -> tuple[TrackedSignalState, bool]:
        """Return (TrackedSignalState, is_duplicate). Suppresses duplicate active alerts."""
        ts = now or datetime.now(timezone.utc)
        direction = action.value
        setup_key = self._build_key(symbol, exchange, strategy_name, direction, horizon.value)

        if action == SignalAction.WAIT:
            # Close out any active directional state for this symbol/exchange/horizon/strategy
            prefix = f"{exchange.upper()}:{symbol.upper()}:{horizon.value}:{strategy_name}:"
            for k, active_st in self._active_by_key.items():
                if k.startswith(prefix) and active_st.status == "ACTIVE":
                    active_st.status = "INVALIDATED"
                    active_st.last_updated = ts
            sig_id = self._build_signal_id(setup_key, ts)
            state = TrackedSignalState(
                signal_id=sig_id,
                setup_key=setup_key,
                symbol=symbol.upper(),
                exchange=exchange.upper(),
                strategy_name=strategy_name,
                direction="WAIT",
                horizon=horizon.value,
                entry_price=entry_price,
                stop_loss=stop_loss,
                invalidation_condition=invalidation_condition,
                created_at=ts,
                last_updated=ts,
                expires_at=ts + self.HORIZON_TTL.get(horizon.value, timedelta(days=2)),
                status="WAIT",
            )
            return state, False

        existing = self._active_by_key.get(setup_key)
        if existing is not None:
            if ts >= existing.expires_at:
                existing.status = "EXPIRED"
            elif self._is_price_invalidated(direction, entry_price, existing.stop_loss):
                existing.status = "INVALIDATED"
            else:
                # Active identical setup: update timestamp and flag duplicate alert suppression
                existing.last_updated = ts
                return existing, True

        ttl = self.HORIZON_TTL.get(horizon.value, timedelta(days=7))
        state = TrackedSignalState(
            signal_id=self._build_signal_id(setup_key, ts),
            setup_key=setup_key,
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            strategy_name=strategy_name,
            direction=direction,
            horizon=horizon.value,
            entry_price=entry_price,
            stop_loss=stop_loss,
            invalidation_condition=invalidation_condition,
            created_at=ts,
            last_updated=ts,
            expires_at=ts + ttl,
            status="ACTIVE",
        )
        self._active_by_key[setup_key] = state
        return state, False

    def list_tracked(self, now: Optional[datetime] = None) -> List[TrackedSignalState]:
        ts = now or datetime.now(timezone.utc)
        for st in self._active_by_key.values():
            if st.status == "ACTIVE" and ts >= st.expires_at:
                st.status = "EXPIRED"
        return sorted(self._active_by_key.values(), key=lambda x: x.last_updated, reverse=True)
