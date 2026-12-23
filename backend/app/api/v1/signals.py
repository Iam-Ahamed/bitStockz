"""Signals endpoints for generating and retrieving persisted BUY/SELL/WAIT signals."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.concurrency import heavy_job_slot, heavy_read_cache
from app.core.security import require_auth, validate_symbol_input
from app.db.session import get_db
from app.models.instrument import Instrument
from app.models.signal import TradingSignal
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.services.decision_ledger import get_shared_decision_ledger
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/signals", tags=["Trading Signals"])
_signal_service = get_shared_signal_service()


@router.get("/generate/{symbol}", response_model=SignalOut)
async def generate_signal(
    symbol: str,
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    exchange: str = Query("NSE", pattern="^(NSE|BSE)$"),
    include_diagnostics: bool = Query(False),
    db: AsyncSession = Depends(get_db),
    principal: str = Depends(require_auth),
) -> SignalOut:
    """Compute and persist a fresh explainable signal for a stock."""
    clean_sym = validate_symbol_input(symbol)
    cache_key = ("signals_generate_get", clean_sym, horizon, exchange, include_diagnostics)
    cached = heavy_read_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        async with heavy_job_slot(principal, "signals_generate_get"):
            analysis = await _signal_service.analyze_stock(
                db=db,
                symbol=clean_sym,
                horizon=horizon,
                exchange=exchange,
                include_backtest=False,
                persist_signal=True,
                include_diagnostics=include_diagnostics,
            )
            heavy_read_cache.set(cache_key, analysis.signal)
            return analysis.signal
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/history", response_model=List[SignalOut])
async def list_signal_history(
    symbol: Optional[str] = Query(None),
    limit: int = Query(25, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> List[SignalOut]:
    """Return recently generated trading signals persisted in PostgreSQL."""
    stmt = (
        select(TradingSignal, Instrument)
        .join(Instrument, TradingSignal.instrument_id == Instrument.id)
        .order_by(desc(TradingSignal.generated_at))
        .limit(limit)
    )
    if symbol:
        stmt = stmt.where(Instrument.symbol == symbol.upper())

    try:
        res = await db.execute(stmt)
        rows = res.all()
    except Exception:
        rows = []

    if rows:
        mm = _signal_service.ml_engine.model_manager
        ledger_by_sig_id = {
            str(e.get("signal_id")): e
            for e in get_shared_decision_ledger()._load().get("entries", [])
            if e.get("signal_id")
        }
        results: List[SignalOut] = []
        for sig, inst in rows:
            risk_pct = None
            if sig.stop_loss and sig.entry_price:
                risk_pct = round(abs(sig.entry_price - sig.stop_loss) / sig.entry_price * 100.0, 2)
            # Hide stored probability unless its recorded model is production-ready
            ledger_entry = ledger_by_sig_id.get(str(sig.signal_id or "")) or {}
            model_ver = ledger_entry.get("model_version")
            model_scope = ledger_entry.get("model_scope")
            is_ready = mm.is_version_production_ready(inst.symbol, sig.horizon, model_ver, model_scope)
            results.append(
                SignalOut(
                    signal_id=sig.signal_id or f"SIG-{inst.symbol}-{sig.id}",
                    symbol=inst.symbol,
                    exchange=inst.exchange,
                    horizon=HorizonType(sig.horizon),
                    timeframe=sig.timeframe,
                    action=SignalAction(sig.action),
                    strategy_name=sig.strategy_name or "MULTI_ENGINE_CONFLUENCE",
                    signal_status=sig.signal_status,
                    invalidation_condition=sig.invalidation_condition or "",
                    expires_at=sig.expires_at,
                    confidence_score=sig.confidence_score,
                    composite_score=sig.composite_score,
                    ml_probability=sig.ml_probability if is_ready else None,
                    regime=sig.regime,
                    risk_plan=RiskPlanOut(
                        approved=sig.action != "WAIT" and sig.suggested_position_qty > 0,
                        entry_price=sig.entry_price,
                        entry_zone=(sig.entry_zone or {}).get("range", []),
                        stop_loss=sig.stop_loss,
                        target_1=sig.target_1,
                        target_2=sig.target_2,
                        risk_reward_ratio=sig.risk_reward_ratio,
                        expected_return_pct=sig.expected_return_pct,
                        risk_pct_to_stop=risk_pct,
                        suggested_quantity=sig.suggested_position_qty,
                    ),
                    rationale=sig.rationale.split("\n"),
                    component_scores=sig.component_scores,
                    shap_drivers=sig.shap_drivers,
                    generated_at=sig.generated_at,
                )
            )
        return results

    # Honest runtime fallback when PostgreSQL ledger has no rows or DB is unavailable
    recent = _signal_service.get_recent_signals(symbol=symbol, limit=limit)
    if recent:
        return recent

    tracked = _signal_service.duplicate_controller.list_tracked()
    if symbol:
        tracked = [t for t in tracked if t.symbol.upper() == symbol.upper()]
    return [
        SignalOut(
            signal_id=t.signal_id,
            symbol=t.symbol,
            exchange=t.exchange,
            horizon=HorizonType(t.horizon),
            timeframe="1d",
            action=SignalAction(t.direction) if t.direction in ("BUY", "SELL", "WAIT") else SignalAction.WAIT,
            strategy_name=t.strategy_name,
            confidence_score=65.0 if t.direction in ("BUY", "SELL") else 45.0,
            composite_score=50.0 if t.direction == "BUY" else (-50.0 if t.direction == "SELL" else 0.0),
            regime="RUNTIME_TRACKED",
            signal_status=t.status,
            invalidation_condition=t.invalidation_condition,
            expires_at=t.expires_at,
            risk_plan=RiskPlanOut(
                approved=t.direction in ("BUY", "SELL"),
                entry_price=t.entry_price,
                stop_loss=t.stop_loss,
            ),
            rationale=[f"Tracked {t.strategy_name} ({t.status})"],
            component_scores={},
            shap_drivers={},
            generated_at=t.last_updated,
        )
        for t in tracked[:limit]
    ]


@router.get("/ledger")
async def get_signal_decision_ledger(
    symbol: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    """Return full Signal Decision Ledger (strategy_id, gate map, risk audit, timestamps, outcomes)."""
    clean_sym = validate_symbol_input(symbol) if symbol else None
    ledger = get_shared_decision_ledger()
    summary = ledger.get_health_summary()
    return {
        "entries": ledger.list_entries(symbol=clean_sym, limit=limit),
        "total_ledger_entries": summary["total_ledger_entries"],
        "disabled_strategies": summary["disabled_strategies"],
        "strategy_rolling_metrics": summary["strategy_rolling_metrics"],
        "last_health_check_at": summary["last_health_check_at"],
        "arbitration": summary["arbitration"],
    }
