"""Recent-signal feed & database persistence helpers for SignalService."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.instrument import Instrument
from app.models.signal import TradingSignal
from app.schemas.common import SignalAction
from app.schemas.signal import SignalOut
from app.services.state_store import StateStore

logger = get_logger(__name__)


def record_recent_signal(recent_signals: List[SignalOut], recent_store: StateStore, signal: SignalOut) -> List[SignalOut]:
    updated = [signal, *recent_signals][:60]
    try:
        recent_store.write({"signals": [s.model_dump(mode="json") for s in updated]})
    except Exception as exc:
        logger.debug("recent_signal_persist_skipped", error=str(exc))
    return updated


def hydrate_recent_signals(recent_store: StateStore) -> List[SignalOut]:
    """Load the shared recent-signal feed when this process has not seen one yet."""
    try:
        payload = recent_store.read() or {}
    except Exception as exc:
        logger.debug("recent_signal_hydrate_skipped", error=str(exc))
        return []
    restored: List[SignalOut] = []
    for rec in payload.get("signals", [])[:60]:
        try:
            restored.append(SignalOut.model_validate(rec))
        except Exception:
            continue
    return restored


async def save_signal_to_db(db: AsyncSession, data_engine, symbol: str, exchange: str, signal) -> None:
    try:
        meta = data_engine.get_instrument_meta(symbol, exchange)
        res = await db.execute(select(Instrument).where(Instrument.yahoo_symbol == meta.yahoo_symbol))
        inst = res.scalar_one_or_none()
        if inst is None:
            inst = Instrument(
                symbol=meta.symbol,
                yahoo_symbol=meta.yahoo_symbol,
                name=meta.name,
                exchange=meta.exchange,
                sector=meta.sector,
                instrument_type=meta.instrument_type,
                isin=meta.isin,
                tick_size=meta.tick_size,
                lot_size=meta.lot_size,
                index_memberships=list(meta.index_memberships),
            )
            db.add(inst)
            await db.flush()

        record = TradingSignal(
            instrument_id=inst.id,
            horizon=signal.horizon.value,
            timeframe=signal.timeframe,
            action=signal.action.value,
            signal_id=signal.signal_id,
            strategy_id=signal.strategy_id or signal.strategy_name,
            strategy_name=signal.strategy_name,
            entry_type=signal.entry_type,
            signal_status=signal.signal_status,
            invalidation_condition=signal.invalidation_condition,
            expires_at=signal.expires_at,
            entry_zone={"range": signal.risk_plan.entry_zone},
            gate_pass_fail_map={
                str(g.get("gate")): {"passed": bool(g.get("passed")), "reason": str(g.get("reason", ""))}
                for g in (signal.entry_quality_gates or [])
                if g.get("gate")
            },
            risk_gate_audit={
                "approved": bool(signal.risk_plan.approved),
                "reasons": list(signal.risk_plan.risk_reasons or []),
                "warnings": list(signal.risk_plan.risk_warnings or []),
                "position_size_multiplier": float(signal.risk_plan.position_size_multiplier),
            },
            blocking_reasons=list(signal.blocking_reasons or []),
            data_timestamp=signal.last_data_update,
            data_freshness_label=signal.data_freshness_label,
            realized_outcome={"status": "SKIPPED_WAIT" if signal.action == SignalAction.WAIT else "PENDING"},
            confidence_score=signal.confidence_score,
            composite_score=signal.composite_score,
            ml_probability=signal.ml_probability,
            entry_price=signal.risk_plan.entry_price,
            stop_loss=signal.risk_plan.stop_loss,
            target_1=signal.risk_plan.target_1,
            target_2=signal.risk_plan.target_2,
            risk_reward_ratio=signal.risk_plan.risk_reward_ratio,
            expected_return_pct=signal.risk_plan.expected_return_pct,
            suggested_position_qty=signal.risk_plan.suggested_quantity,
            regime=signal.regime,
            rationale="\n".join(signal.rationale),
            component_scores=signal.component_scores,
            shap_drivers=signal.shap_drivers,
        )
        db.add(record)
        await db.commit()
    except Exception as exc:
        logger.warning("signal_persist_failed", symbol=symbol, error=str(exc))
        await db.rollback()
