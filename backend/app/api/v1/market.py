"""Market instruments, OHLCV, provider capabilities, India intelligence & refresh endpoints."""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import require_auth, validate_symbol_input, validate_timeframe_input
from app.db.session import get_db
from app.schemas.market_data import (
    InstrumentOut,
    MarketOverviewResponse,
    OHLCVResponse,
    ProviderCapabilityOut,
    RefreshRequest,
    RefreshResponse,
)
from app.services.market_service import get_shared_market_service
from app.services.refresh_service import get_shared_refresh_service

router = APIRouter(prefix="/market", tags=["Market Data"])
_market_service = get_shared_market_service()
_refresh_service = get_shared_refresh_service()


@router.get("/instruments", response_model=List[InstrumentOut])
async def list_instruments(
    exchange: Optional[str] = Query(None, pattern="^(NSE|BSE)$"),
    index: Optional[str] = Query(None),
    q: Optional[str] = Query(None, max_length=64),
    limit: Optional[int] = Query(None, ge=1, le=2500),
    db: AsyncSession = Depends(get_db),
) -> List[InstrumentOut]:
    """List NSE/BSE tracked equities and indices with optional exchange/index/search filter."""
    return await _market_service.list_instruments_with_quotes(
        db=db, exchange=exchange, index_filter=index, query=q, limit=limit
    )


@router.get("/instruments/search", response_model=List[InstrumentOut])
async def search_instruments(
    q: str = Query(..., min_length=1, max_length=64),
    exchange: Optional[str] = Query(None, pattern="^(NSE|BSE)$"),
    limit: int = Query(30, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> List[InstrumentOut]:
    """Search across all loaded NSE/BSE instruments by symbol, company name, sector, or ISIN."""
    return await _market_service.list_instruments_with_quotes(
        db=db, exchange=exchange, query=q, limit=limit
    )


@router.get("/overview", response_model=MarketOverviewResponse)
async def get_market_overview(db: AsyncSession = Depends(get_db)) -> MarketOverviewResponse:
    """Return Indian market session status, NIFTY/SENSEX/IndiaVIX pulse, sectors & dataset provenance."""
    return await _market_service.get_market_overview(db=db)


@router.get("/providers", response_model=List[ProviderCapabilityOut])
async def list_providers() -> List[ProviderCapabilityOut]:
    """Inspect configured Indian broker & exchange data providers and verified API limits."""
    caps = _market_service.data_engine.list_provider_capabilities()
    return [ProviderCapabilityOut(**c) for c in caps]


@router.post("/bhavcopy/sync")
async def sync_nse_bhavcopy(
    calendar_days: int = Query(210, ge=5, le=365),
    _: str = Depends(require_auth),
) -> dict:
    """Download missing NSE UDiFF EOD Bhavcopy archives into local fast SQLite store."""
    import asyncio
    allowed = {
        i.symbol
        for i in _market_service.data_engine.list_universe(exchange="NSE")
        if i.instrument_type == "EQUITY"
    }
    res = await asyncio.to_thread(
        _market_service.data_engine.bhavcopy_store.sync_recent_days,
        calendar_days=calendar_days,
        max_workers=10,
        allowed_symbols=allowed,
    )
    _market_service._bhav_quotes_cache = None
    return res


@router.post("/refresh", response_model=RefreshResponse)
async def refresh_market_data(
    payload: Optional[RefreshRequest] = None,
    db: AsyncSession = Depends(get_db),
    _: str = Depends(require_auth),
) -> RefreshResponse:
    """Trigger incremental data refresh: fetch delta bars, update DB, invalidate cache & recalculate signals."""
    req = payload or RefreshRequest()
    clean_syms = [validate_symbol_input(s) for s in req.symbols] if req.symbols else None
    clean_tfs = [validate_timeframe_input(t) for t in req.timeframes]
    return await _refresh_service.refresh_incremental(
        db=db,
        symbols=clean_syms,
        timeframes=clean_tfs,
        exchange=req.exchange,
        recalculate_signals=req.recalculate_signals,
    )


@router.post("/refresh/orchestrate")
async def orchestrate_manual_refresh(
    payload: Optional[RefreshRequest] = None,
    db: AsyncSession = Depends(get_db),
    _: str = Depends(require_auth),
) -> dict:
    """Run full 12-step manual refresh orchestration returning tracked job status, progress & timestamp."""
    req = payload or RefreshRequest()
    clean_syms = [validate_symbol_input(s) for s in req.symbols] if req.symbols else None
    clean_tfs = [validate_timeframe_input(t) for t in req.timeframes]
    return await _refresh_service.orchestrate_refresh(
        db=db,
        symbols=clean_syms,
        timeframes=clean_tfs,
        exchange=req.exchange,
        recalculate_signals=req.recalculate_signals,
    )


@router.get("/refresh/jobs/{job_id}")
async def get_refresh_job_status(job_id: str) -> dict:
    """Poll progress and exact completion timestamp of a refresh orchestration job."""
    job = _refresh_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Refresh job {job_id} not found")
    return job


@router.get("/ohlcv/{symbol}", response_model=OHLCVResponse)
async def get_ohlcv(
    symbol: str,
    timeframe: str = Query("1d", pattern="^(1m|3m|5m|15m|30m|1h|1d|1wk)$"),
    exchange: str = Query("NSE", pattern="^(NSE|BSE)$"),
    limit: int = Query(180, ge=20, le=500),
    db: AsyncSession = Depends(get_db),
) -> OHLCVResponse:
    """Fetch validated OHLCV candles (including resampled 3m/30m/1wk) with freshness metadata."""
    clean_sym = validate_symbol_input(symbol)
    resp, _ = await _market_service.get_ohlcv_with_indicators(
        db=db,
        symbol=clean_sym,
        timeframe=timeframe,
        exchange=exchange,
        limit=limit,
    )
    if not resp.validation_passed:
        raise HTTPException(
            status_code=404,
            detail={"message": f"No valid market data for {symbol}", "warnings": resp.validation_warnings},
        )
    return resp


@router.get("/breadth")
async def get_market_breadth(
    universe: str = Query("NIFTY50", pattern="^(NIFTY50|NIFTY100|NIFTY200)$"),
) -> dict:
    """Compute StockBee-style market breadth (% above 20/50/200 SMA, 4%+ movers) across the universe."""
    import asyncio
    from app.engines.market_intelligence.breadth import compute_universe_breadth

    insts = _market_service.data_engine.list_universe(exchange="NSE", index_filter=universe)
    items = [(i.symbol, "NSE") for i in insts if i.instrument_type == "EQUITY"][:100]
    reports = await asyncio.to_thread(
        _market_service.data_engine.fetch_batch_ohlcv,
        items,
        "1d",
        "2y",
        60,
    )
    datasets = {
        sym: rep.cleaned_df
        for (sym, _), rep in reports.items()
        if rep.passed and rep.cleaned_df is not None and not rep.cleaned_df.empty
    }
    return {"universe": universe, **compute_universe_breadth(datasets)}


@router.get("/sector-rankings")
async def get_sector_group_rankings(
    universe: str = Query("NIFTY100", pattern="^(NIFTY50|NIFTY100|NIFTY200)$"),
) -> dict:
    """Compute cross-sectional sector/industry group rankings across the NSE universe."""
    import asyncio
    from app.engines.market_intelligence.sector_rankings import compute_sector_group_rankings

    insts = _market_service.data_engine.list_universe(exchange="NSE", index_filter=universe)
    equities = [i for i in insts if i.instrument_type == "EQUITY"][:100]
    sector_map = {i.symbol: i.sector for i in equities if i.sector}
    items = [(sym, "NSE") for sym in sector_map.keys()] + [("NIFTY50", "NSE")]
    reports = await asyncio.to_thread(
        _market_service.data_engine.fetch_batch_ohlcv,
        items,
        "1d",
        "1y",
        60,
    )
    datasets = {
        sym: rep.cleaned_df
        for (sym, _), rep in reports.items()
        if sym != "NIFTY50" and sym in sector_map and rep.passed and rep.cleaned_df is not None and not rep.cleaned_df.empty
    }
    bench_rep = reports.get(("NIFTY50", "NSE"))
    bench_df = (
        bench_rep.cleaned_df
        if bench_rep is not None and bench_rep.passed and bench_rep.cleaned_df is not None and not bench_rep.cleaned_df.empty
        else None
    )
    return {
        "universe": universe,
        "rankings": compute_sector_group_rankings(datasets, sector_map, benchmark_df=bench_df),
    }
