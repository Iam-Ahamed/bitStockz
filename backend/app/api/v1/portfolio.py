"""Portfolio, Watchlists, Saved Screeners & Paper Trading API Endpoints."""

import asyncio
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.security import require_auth, validate_symbol_input
from app.db.session import get_db
from app.engines.risk.manager import RiskManagementEngine
from app.models.instrument import Instrument
from app.models.signal import TradingSignal
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.schemas.terminal import (
    PaperTradeCloseRequest,
    PaperTradeOpenRequest,
    PaperTradeOut,
    PortfolioSummaryResponse,
    PositionSizeRequest,
    SavedScreenerCreateRequest,
    SavedScreenerOut,
    WatchlistCreateRequest,
    WatchlistOut,
    WatchlistStockRequest,
)
from app.services.decision_ledger import get_shared_decision_ledger
from app.services.portfolio_service import get_shared_portfolio_service
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/portfolio", tags=["Portfolio & Watchlists"])
logger = get_logger(__name__)
_portfolio_service = get_shared_portfolio_service()
_signal_service = get_shared_signal_service()
_risk_engine = RiskManagementEngine()


@router.get("/summary", response_model=PortfolioSummaryResponse)
async def get_portfolio_summary(db: AsyncSession = Depends(get_db)) -> PortfolioSummaryResponse:
    """Return personal watchlists, saved stocks, open/closed paper trades, exposure & signal history."""
    view = await asyncio.to_thread(_portfolio_service.get_portfolio_view)

    signal_history: List[SignalOut] = []
    try:
        stmt = (
            select(TradingSignal, Instrument)
            .join(Instrument, TradingSignal.instrument_id == Instrument.id)
            .order_by(desc(TradingSignal.generated_at))
            .limit(25)
        )
        res = await db.execute(stmt)
        for sig, inst in res.all():
            signal_history.append(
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
                    ml_probability=sig.ml_probability,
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
                        suggested_quantity=sig.suggested_position_qty,
                    ),
                    rationale=sig.rationale.split("\n"),
                    component_scores=sig.component_scores,
                    shap_drivers=sig.shap_drivers,
                    generated_at=sig.generated_at,
                )
            )
    except Exception:
        pass

    if not signal_history:
        signal_history = _signal_service.get_recent_signals(limit=25)

    if not signal_history:
        for t in _signal_service.duplicate_controller.list_tracked()[:25]:
            signal_history.append(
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
                    risk_plan=RiskPlanOut(approved=t.direction in ("BUY", "SELL"), entry_price=t.entry_price, stop_loss=t.stop_loss),
                    rationale=[f"Tracked {t.strategy_name} ({t.status})"],
                    component_scores={},
                    shap_drivers={},
                    generated_at=t.last_updated,
                )
            )

    return PortfolioSummaryResponse(**view, signal_history=signal_history)


@router.post("/watchlists", response_model=WatchlistOut)
async def create_watchlist(req: WatchlistCreateRequest, _: str = Depends(require_auth)) -> WatchlistOut:
    return await asyncio.to_thread(_portfolio_service.create_watchlist, req.name)


@router.delete("/watchlists/{watchlist_id}", response_model=List[WatchlistOut])
async def delete_watchlist(watchlist_id: str, _: str = Depends(require_auth)) -> List[WatchlistOut]:
    try:
        return await asyncio.to_thread(_portfolio_service.delete_watchlist, watchlist_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/watchlists/stocks", response_model=List[WatchlistOut])
async def add_watchlist_stock(req: WatchlistStockRequest, _: str = Depends(require_auth)) -> List[WatchlistOut]:
    clean_sym = validate_symbol_input(req.symbol)
    return await asyncio.to_thread(_portfolio_service.add_stock_to_watchlist, req.watchlist_id, clean_sym, req.exchange)


@router.delete("/watchlists/{watchlist_id}/stocks/{symbol}", response_model=List[WatchlistOut])
async def remove_watchlist_stock(
    watchlist_id: str, symbol: str, exchange: str = "NSE", _: str = Depends(require_auth)
) -> List[WatchlistOut]:
    clean_sym = validate_symbol_input(symbol)
    return await asyncio.to_thread(_portfolio_service.remove_stock_from_watchlist, watchlist_id, clean_sym, exchange)


@router.get("/saved-screeners", response_model=List[SavedScreenerOut])
async def list_saved_screeners() -> List[SavedScreenerOut]:
    return _portfolio_service.list_saved_screeners()


@router.post("/saved-screeners", response_model=SavedScreenerOut)
async def create_saved_screener(req: SavedScreenerCreateRequest, _: str = Depends(require_auth)) -> SavedScreenerOut:
    return _portfolio_service.save_screener(req)


@router.delete("/saved-screeners/{screener_id}", response_model=List[SavedScreenerOut])
async def delete_saved_screener(screener_id: str, _: str = Depends(require_auth)) -> List[SavedScreenerOut]:
    return _portfolio_service.delete_saved_screener(screener_id)


@router.post("/paper-trades", response_model=PaperTradeOut)
async def open_paper_trade(req: PaperTradeOpenRequest, _: str = Depends(require_auth)) -> PaperTradeOut:
    validate_symbol_input(req.symbol)

    def _open_sync() -> PaperTradeOut:
        regime = "SIDEWAYS_MARKET"
        try:
            rep = _signal_service.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="6mo", min_bars=25)
            if rep.passed:
                reg_info = _signal_service.intel_engine.classify_regime(
                    _signal_service.tech_engine.compute_dataframe(rep.cleaned_df)
                )
                regime = str(reg_info.get("regime", regime))
        except Exception as exc:
            logger.debug("paper_trade_regime_lookup_failed", symbol=req.symbol, error=str(exc))
        return _portfolio_service.open_paper_trade(req, regime=regime)

    try:
        return await asyncio.to_thread(_open_sync)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/paper-trades/{trade_id}/close", response_model=PaperTradeOut)
async def close_paper_trade(
    trade_id: str, req: PaperTradeCloseRequest, _: str = Depends(require_auth)
) -> PaperTradeOut:
    try:
        trade = await asyncio.to_thread(_portfolio_service.close_paper_trade, trade_id, req)
        if trade.signal_id:
            get_shared_decision_ledger().record_realized_outcome(
                signal_id=trade.signal_id,
                exit_price=trade.exit_price,
                return_pct=trade.return_pct,
                net_pnl_inr=trade.realized_pnl_inr,
                outcome_status=trade.exit_reason or "CLOSED",
            )
        return trade
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/paper-trades/evaluate", response_model=List[PaperTradeOut])
async def evaluate_paper_trades(_: str = Depends(require_auth)) -> List[PaperTradeOut]:
    """Evaluate open paper trades against latest bars for stop-loss, gap-through-stop & targets."""
    trades = await asyncio.to_thread(_portfolio_service.evaluate_open_trades_against_market)
    ledger = get_shared_decision_ledger()
    for trade in trades:
        if trade.signal_id and trade.status == "CLOSED":
            ledger.record_realized_outcome(
                signal_id=trade.signal_id,
                exit_price=trade.exit_price,
                return_pct=trade.return_pct,
                net_pnl_inr=trade.realized_pnl_inr,
                outcome_status=trade.exit_reason or "CLOSED",
            )
    return trades


@router.post("/position-size")
async def calculate_position_size(req: PositionSizeRequest) -> Dict[str, Any]:
    """Compute cost- and liquidity-adjusted whole-share sizing + institutional risk checks."""
    clean_sym = validate_symbol_input(req.symbol)

    def _size_sync() -> Dict[str, Any]:
        avg_turnover_inr = 50_000_000.0
        df_cand = None
        try:
            rep = _signal_service.data_engine.fetch_ohlcv(clean_sym, timeframe="1d", exchange=req.exchange, period="3mo", min_bars=20)
            if rep.passed and not rep.cleaned_df.empty:
                df_cand = rep.cleaned_df
                avg_turnover_inr = float((df_cand["close"].tail(20) * df_cand["volume"].tail(20)).mean())
        except Exception as exc:
            logger.debug("position_size_turnover_lookup_failed", symbol=clean_sym, error=str(exc))

        sizing = _risk_engine.calculate_position_size(
            capital_inr=req.capital_inr,
            risk_pct=req.risk_pct,
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            avg_daily_turnover_inr=avg_turnover_inr,
            mode=req.mode,
        )

        view = _portfolio_service.get_portfolio_view()
        exp = view["exposure"]
        open_trades = view["open_trades"]
        inst_meta = _signal_service.data_engine.get_instrument_meta(clean_sym, req.exchange)
        sector = inst_meta.sector or "Other"
        sector_exp_inr = float(exp.sector_exposure.get(sector, 0.0))

        open_closes = {}
        for t in open_trades[:5]:
            try:
                r_o = _signal_service.data_engine.fetch_ohlcv(t.symbol, timeframe="1d", exchange=t.exchange, period="3mo", min_bars=20)
                if r_o.passed:
                    open_closes[t.symbol] = r_o.cleaned_df["close"]
            except Exception:
                continue
        corr_info = _risk_engine.compute_portfolio_correlation(
            df_cand["close"] if df_cand is not None else None,
            open_closes,
        )

        ev_flags = []
        if inst_meta.fno_ban_active:
            ev_flags.append("NSE_FNO_BAN")
        if inst_meta.surveillance_tier != "NONE":
            ev_flags.append(inst_meta.surveillance_tier)

        risk_checks = _risk_engine.evaluate_institutional_risk_checks(
            capital_inr=req.capital_inr,
            new_allocation_inr=sizing["allocated_capital_inr"],
            risk_to_stop_inr=sizing["max_loss_with_costs_inr"],
            rr_ratio=2.0,
            avg_daily_turnover_cr=round(avg_turnover_inr / 1e7, 2),
            df=df_cand,
            daily_realized_loss_inr=min(0.0, exp.realized_pnl_inr),
            open_positions_count=exp.open_positions_count,
            sector_exposure_inr=sector_exp_inr,
            max_portfolio_correlation_seen=corr_info["max_correlation"],
            circuit_limit_pct=inst_meta.circuit_limit_pct,
            event_risk_flags=ev_flags,
            invalidation_condition=f"Stop-loss breach at ₹{req.stop_loss:.2f}",
        )

        return {
            "sizing": sizing,
            "correlation": corr_info,
            "risk_audit": risk_checks,
        }

    return await asyncio.to_thread(_size_sync)
