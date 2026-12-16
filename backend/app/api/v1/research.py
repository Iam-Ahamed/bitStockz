"""Autonomous Quant Strategy Research Lab API (research-only, human-approved promotion)."""

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.security import require_auth, validate_symbol_input
from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
from app.engines.research.catalog import list_hypotheses
from app.engines.research.pattern_matcher import find_similar_historical_windows
from app.services.research_service import get_shared_research_service

router = APIRouter(prefix="/research", tags=["Research Lab"])


class RunExperimentRequest(BaseModel):
    hypothesis_id: str = Field(..., min_length=2, max_length=64)
    symbols: Optional[List[str]] = None
    start_date: Optional[str] = Field(None, max_length=10)
    end_date: Optional[str] = Field(None, max_length=10)
    horizon: Optional[str] = Field(None, pattern="^(scalping|intraday|short_term|swing)$")
    initial_capital: float = Field(1_000_000.0, gt=0.0)


class RunCycleRequest(BaseModel):
    hypothesis_ids: Optional[List[str]] = None
    symbols: Optional[List[str]] = None
    initial_capital: float = Field(1_000_000.0, gt=0.0)


class ApprovalRequest(BaseModel):
    approver: str = Field(..., min_length=1, max_length=120)
    note: str = Field("", max_length=500)


class RejectRequest(BaseModel):
    approver: str = Field(..., min_length=1, max_length=120)
    reason: str = Field("", max_length=500)


class RollbackRequest(BaseModel):
    approver: str = Field(..., min_length=1, max_length=120)
    target_experiment_id: Optional[str] = None


@router.get("/overview")
async def research_overview() -> Dict[str, Any]:
    return get_shared_research_service().overview()


@router.get("/hypotheses")
async def research_hypotheses() -> Dict[str, Any]:
    return {"hypotheses": list_hypotheses()}


@router.get("/experiments")
async def list_experiments(
    status: Optional[str] = Query(None),
    hypothesis_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> Dict[str, Any]:
    items = get_shared_research_service().list_experiments(
        status=status, hypothesis_id=hypothesis_id, limit=limit
    )
    return {"experiments": items, "count": len(items)}


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: str) -> Dict[str, Any]:
    exp = get_shared_research_service().get_experiment(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
    return exp


@router.post("/experiments")
async def run_experiment(req: RunExperimentRequest, _: str = Depends(require_auth)) -> Dict[str, Any]:
    service = get_shared_research_service()
    try:
        return await asyncio.to_thread(
            service.run_experiment,
            req.hypothesis_id,
            req.symbols,
            req.start_date,
            req.end_date,
            req.horizon,
            req.initial_capital,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/pattern-match/{symbol}")
async def research_pattern_match(
    symbol: str,
    window_bars: int = Query(20, ge=5, le=60),
    forward_bars: int = Query(5, ge=1, le=30),
    top_k: int = Query(5, ge=1, le=10),
) -> Dict[str, Any]:
    """Find top-k similar historical price-return windows (research-only diagnostic)."""
    clean_sym = validate_symbol_input(symbol)
    rep = await asyncio.to_thread(get_shared_data_engine().fetch_ohlcv, clean_sym, "1d", "NSE", 500)
    matches = find_similar_historical_windows(
        rep.df,
        window_bars=window_bars,
        forward_bars=forward_bars,
        top_k=top_k,
    )
    return {
        "symbol": clean_sym,
        "window_bars": window_bars,
        "forward_bars": forward_bars,
        "matches": matches,
    }


@router.post("/experiments/{experiment_id}/promote")
async def promote_experiment(
    experiment_id: str, req: ApprovalRequest, _: str = Depends(require_auth)
) -> Dict[str, Any]:
    service = get_shared_research_service()
    try:
        return service.promote(experiment_id, approver=req.approver, note=req.note)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/experiments/{experiment_id}/reject")
async def reject_experiment(
    experiment_id: str, req: RejectRequest, _: str = Depends(require_auth)
) -> Dict[str, Any]:
    service = get_shared_research_service()
    try:
        return service.reject(experiment_id, approver=req.approver, reason=req.reason)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/champion")
async def get_champion() -> Dict[str, Any]:
    service = get_shared_research_service()
    return {
        "champion": service.governance.get_champion(),
        "history": service.governance.history(limit=20),
        "approvals": service.governance.approvals(limit=20),
    }


@router.post("/champion/rollback")
async def rollback_champion(req: RollbackRequest, _: str = Depends(require_auth)) -> Dict[str, Any]:
    service = get_shared_research_service()
    try:
        return service.rollback(approver=req.approver, target_experiment_id=req.target_experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/leaderboard")
async def leaderboard(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    return {"leaderboard": get_shared_research_service().leaderboard(limit=limit)}


@router.get("/paper-monitor")
async def paper_monitor() -> Dict[str, Any]:
    return get_shared_research_service().paper_monitor()


@router.get("/model-health")
async def model_health() -> Dict[str, Any]:
    return get_shared_research_service().model_health()


@router.get("/reports")
async def reports() -> Dict[str, Any]:
    service = get_shared_research_service()
    return {
        "markdown": service.report_text(),
        "cycles": service.latest_cycles(limit=10),
    }


@router.post("/cycle/run")
async def run_cycle(req: RunCycleRequest, _: str = Depends(require_auth)) -> Dict[str, Any]:
    service = get_shared_research_service()
    try:
        return await asyncio.to_thread(
            service.run_cycle,
            req.hypothesis_ids,
            req.symbols,
            req.initial_capital,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/pattern-match/{symbol}")
async def research_pattern_match(
    symbol: str,
    window_bars: int = Query(20, ge=5, le=60),
    forward_bars: int = Query(5, ge=1, le=30),
    top_k: int = Query(5, ge=1, le=10),
) -> Dict[str, Any]:
    """Find top-k similar historical price-return windows (research-only diagnostic)."""
    clean_sym = validate_symbol_input(symbol)
    rep = await asyncio.to_thread(get_shared_data_engine().fetch_ohlcv, clean_sym, "1d", "NSE", 500)
    matches = find_similar_historical_windows(
        rep.df,
        window_bars=window_bars,
        forward_bars=forward_bars,
        top_k=top_k,
    )
    return {
        "symbol": clean_sym,
        "window_bars": window_bars,
        "forward_bars": forward_bars,
        "matches": matches,
    }
