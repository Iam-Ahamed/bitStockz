"""Performance, Walk-Forward Validation, Acceptance Rules & Optuna Optimization Endpoints."""

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.core.concurrency import heavy_job_slot
from app.core.logging import get_logger
from app.core.security import require_auth, validate_symbol_input
from app.db.session import try_get_db_session
from app.engines.backtesting.acceptance import (
    StrategyAcceptanceEvaluator,
    StrategyAcceptanceThresholds,
)
from app.engines.backtesting.costs import ExecutionCostConfig
from app.engines.backtesting.optimizer import OptunaStrategyOptimizer
from app.engines.backtesting.validation import StrategyValidationEngine
from app.engines.backtesting.walkforward_report import WalkForwardComparisonRunner
from app.engines.strategies.base import StrategyContext
from app.models.backtest import BacktestRun, BacktestTrade
from app.schemas.signal import HorizonType
from app.schemas.terminal import (
    MonthlyPerfRow,
    OptimizeRunRequest,
    PerformanceMetricsBlock,
    PerformanceSummaryResponse,
    RegimePerfRow,
    StrategyPerfRow,
    ValidationRunRequest,
)
from app.services.portfolio_service import get_shared_portfolio_service
from app.services.signal_service import get_shared_signal_service

router = APIRouter(prefix="/performance", tags=["Performance & Validation"])
logger = get_logger(__name__)
_signal_service = get_shared_signal_service()
_portfolio_service = get_shared_portfolio_service()
_validator = StrategyValidationEngine(_signal_service.backtester)
_optimizer = OptunaStrategyOptimizer(_signal_service.backtester, _validator)
_wf_comparator = WalkForwardComparisonRunner()

# Historical backtests only change when new bars arrive, so a short-lived cache
# keeps tab switches instant without ever serving live/paper results as cached.
_SUMMARY_CACHE: Dict[tuple, tuple[float, PerformanceSummaryResponse]] = {}
_SUMMARY_CACHE_TTL_SECONDS = 300.0


def _fetch_enriched_ctx(symbol: str, exchange: str, timeframe: str, horizon: HorizonType):
    period = "2y" if timeframe in ("1d", "1wk") else ("60d" if timeframe in ("15m", "30m", "1h") else "7d")
    rep = _signal_service.data_engine.fetch_ohlcv(
        symbol=symbol.upper(),
        timeframe=timeframe,
        exchange=exchange,
        period=period,
        min_bars=45,
    )
    if not rep.passed or rep.cleaned_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Insufficient historical OHLCV bars for {symbol} ({timeframe}): {rep.warnings}",
        )
    enriched = _signal_service.tech_engine.compute_dataframe(rep.cleaned_df)
    tech_sum = _signal_service.tech_engine.summarize(enriched)
    pa_sum = _signal_service.pa_engine.analyze(enriched)
    smc_sum = _signal_service.smc_engine.analyze(enriched)
    ict_sum = _signal_service.ict_engine.analyze(enriched)
    ctx = StrategyContext(
        symbol=symbol.upper(),
        timeframe=timeframe,
        enriched_df=enriched,
        technical=tech_sum,
        price_action=pa_sum,
        smc=smc_sum,
        ict=ict_sum,
        horizon=horizon.value,
    )
    return enriched, ctx


@router.get("/summary", response_model=PerformanceSummaryResponse)
async def get_performance_summary(
    symbol: str = Query("RELIANCE"),
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    timeframe: str = Query("1d", pattern="^(1m|3m|5m|15m|30m|1h|1d|1wk)$"),
    exchange: str = Query("NSE", pattern="^(NSE|BSE)$"),
) -> PerformanceSummaryResponse:
    """Return walk-forward historical backtest analytics separate from live paper-trading results."""
    clean_sym = validate_symbol_input(symbol)
    cache_key = (clean_sym, horizon.value, timeframe, exchange)
    cached = _SUMMARY_CACHE.get(cache_key)
    if cached is not None and (time.monotonic() - cached[0]) < _SUMMARY_CACHE_TTL_SECONDS:
        return cached[1]

    def _summary_sync() -> PerformanceSummaryResponse:
        period = "2y" if timeframe in ("1d", "1wk") else ("60d" if timeframe in ("15m", "30m", "1h") else "7d")
        rep = _signal_service.data_engine.fetch_ohlcv(
            symbol=clean_sym,
            timeframe=timeframe,
            exchange=exchange,
            period=period,
            min_bars=50,
        )
        if not rep.passed or rep.cleaned_df.empty:
            raise ValueError(
                f"Insufficient historical OHLCV bars to backtest {clean_sym} ({timeframe}): {rep.warnings}"
            )

        bt = _signal_service.backtester.run_comprehensive_backtest(
            df=rep.cleaned_df,
            symbol=clean_sym,
            horizon=horizon.value,
            registry=_signal_service.strategy_registry,
        )

        backtested_block = PerformanceMetricsBlock(
            source_label=f"Historical Walk-Forward Backtest ({clean_sym} · {horizon.value} · {timeframe})",
            bars_evaluated=bt["bars_evaluated"],
            total_trades=bt["total_trades"],
            independent_trades=bt["independent_trades"],
            win_rate_pct=bt["win_rate_pct"],
            profit_factor=bt["profit_factor"],
            expectancy_pct=bt["expectancy_pct"],
            max_drawdown_pct=bt["max_drawdown_pct"],
            avg_return_pct=bt["avg_return_pct"],
            avg_winning_trade_pct=bt["avg_winning_trade_pct"],
            avg_loss_pct=bt["avg_loss_pct"],
            avg_holding_bars=bt["avg_holding_bars"],
            max_consecutive_losses=bt["max_consecutive_losses"],
            gross_return_pct=bt["gross_return_pct"],
            total_execution_costs_inr=bt["total_execution_costs_inr"],
            cost_breakdown=bt["cost_breakdown"],
            gap_through_stop_count=bt["gap_through_stop_count"],
            sharpe_ratio=bt["sharpe_ratio"],
            sortino_ratio=bt["sortino_ratio"],
            calmar_ratio=bt["calmar_ratio"],
            total_return_pct=bt["total_return_pct"],
            monthly_performance=[MonthlyPerfRow(**row) for row in bt["monthly_performance"]],
            strategy_performance=[StrategyPerfRow(**row) for row in bt["strategy_performance"]],
            regime_performance=[RegimePerfRow(**row) for row in bt["regime_performance"]],
            note="Causal next-bar-open simulation deducting Indian brokerage, STT, GST, exchange/SEBI/stamp fees, spread, impact & gap-through-stop fills.",
        )

        paper_block = _portfolio_service.compute_paper_performance()
        live_vs_bt = _portfolio_service.compare_live_vs_backtest(backtested_block)

        return PerformanceSummaryResponse(
            symbol=clean_sym,
            horizon=horizon,
            generated_at_iso=datetime.now(timezone.utc).isoformat(),
            backtested=backtested_block,
            paper_trading=paper_block,
            live_vs_backtest_comparison=live_vs_bt,
        )

    try:
        result = await asyncio.to_thread(_summary_sync)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if len(_SUMMARY_CACHE) > 64:
        _SUMMARY_CACHE.clear()
    _SUMMARY_CACHE[cache_key] = (time.monotonic(), result)
    return result


@router.post("/validate", dependencies=[Depends(require_auth)])
async def validate_strategy(req: ValidationRunRequest, request: Request) -> Dict[str, Any]:
    """Run chronological split, purged CV + embargo, Monte Carlo, sensitivity & acceptance rules off loop."""
    principal = getattr(request.state, "principal", "dev-anonymous")
    clean_sym = validate_symbol_input(req.symbol)

    def _validate_sync():
        enriched, ctx = _fetch_enriched_ctx(clean_sym, req.exchange, req.timeframe, req.horizon)
        strats = _signal_service.strategy_registry.list_strategies(horizon=req.horizon.value)
        strat = next((s for s in strats if s.strategy_name == req.strategy_name), None) if req.strategy_name else (strats[0] if strats else None)
        if strat is None:
            raise HTTPException(status_code=404, detail=f"Strategy not found for horizon {req.horizon.value}")

        signals = strat.signal_series(ctx)
        mode = (req.cost_mode or ("INTRADAY" if req.horizon in (HorizonType.SCALPING, HorizonType.INTRADAY) else "DELIVERY")).upper()
        cost_cfg = ExecutionCostConfig(
            mode=mode,
            brokerage_pct=req.brokerage_pct,
            brokerage_cap_inr=req.brokerage_cap_inr,
            half_spread_bps=req.half_spread_bps,
            base_slippage_bps=req.base_slippage_bps,
        )

        target_map = {"scalping": 0.008, "intraday": 0.015, "short_term": 0.025, "swing": 0.06}
        hold_map = {"scalping": 3, "intraday": 4, "short_term": 7, "swing": 20}

        val_res = _validator.validate_strategy(
            enriched=enriched,
            signals=signals,
            strategy_name=strat.strategy_name,
            horizon=req.horizon.value,
            target_return_pct=target_map.get(req.horizon.value, 0.025),
            max_holding_bars=hold_map.get(req.horizon.value, 7),
            cost_config=cost_cfg,
        )

        trades = val_res.pop("full_trades", [])
        full_sim = val_res.pop("full_sim", {})

        regime_map: Dict[str, List] = {}
        for t in trades:
            regime_map.setdefault(t.regime, []).append(t)
        regime_perf = [
            {
                "regime": r,
                "trades": len(ts),
                "win_rate_pct": round(sum(1 for t in ts if t.pnl > 0) / len(ts) * 100.0, 2),
                "avg_return_pct": round(float(np.mean([t.return_pct for t in ts])), 2),
            }
            for r, ts in regime_map.items()
        ]

        stock_perf: List[Dict[str, Any]] = []
        sector_agg: Dict[str, List[float]] = {}
        basket = [clean_sym, "TCS", "HDFCBANK", "INFY"]
        seen_syms = set()
        for sym in basket:
            if sym in seen_syms:
                continue
            seen_syms.add(sym)
            try:
                b_enr, b_ctx = _fetch_enriched_ctx(sym, "NSE", req.timeframe, req.horizon)
                b_sigs = strat.signal_series(b_ctx)
                b_sim = _signal_service.backtester.run_signal_series_backtest(
                    b_enr, b_sigs, strat.strategy_name,
                    target_return_pct=target_map.get(req.horizon.value, 0.025),
                    max_holding_bars=hold_map.get(req.horizon.value, 7),
                    cost_config=cost_cfg, horizon=req.horizon.value,
                )
                b_summ = _validator._summarize_trades(b_sim["trades"])
                meta = _signal_service.data_engine.get_instrument_meta(sym, "NSE")
                sec_name = meta.sector or "Equity"
                stock_perf.append({"symbol": sym, "sector": sec_name, **b_summ})
                sector_agg.setdefault(sec_name, []).append(float(b_summ["net_return_pct"]))
            except Exception as exc:
                logger.debug("basket_backtest_skipped", symbol=sym, error=str(exc))
                continue

        sector_perf = [
            {"sector": s, "stocks_tested": len(vals), "avg_net_return_pct": round(float(np.mean(vals)), 2)}
            for s, vals in sector_agg.items()
        ]

        paper_block = _portfolio_service.compute_paper_performance()
        oos_ret = float(val_res["chronological_split"]["out_of_sample"]["net_return_pct"])
        summ = _validator._summarize_trades(trades)
        eq_rets = full_sim.get("equity_returns")
        down = eq_rets[eq_rets < 0] if eq_rets is not None and len(eq_rets) > 0 else []
        sortino = (
            round(float((eq_rets.mean() / down.std(ddof=1)) * (252 ** 0.5)), 2)
            if eq_rets is not None and len(down) > 2 and down.std(ddof=1) > 0
            else 0.0
        )
        max_dd = float(full_sim.get("max_drawdown_pct", 0.0))
        calmar = round(summ["net_return_pct"] / max_dd, 2) if max_dd > 0 else 0.0

        thresholds = StrategyAcceptanceThresholds(
            min_net_expectancy_pct=req.min_net_expectancy_pct,
            min_oos_return_pct=req.min_oos_return_pct,
            max_drawdown_pct=req.max_drawdown_pct,
            min_regime_stability_ratio=req.min_regime_stability_ratio,
            min_independent_trades=req.min_independent_trades,
            max_top2_trade_profit_share=req.max_top2_trade_profit_share,
            require_paper_confirmation=req.require_paper_confirmation,
        )
        acceptance = StrategyAcceptanceEvaluator.evaluate(
            strategy_name=strat.strategy_name,
            trades=trades,
            net_expectancy_pct=summ["expectancy_pct"],
            oos_return_pct=oos_ret,
            max_drawdown_pct=max_dd,
            regime_performance=regime_perf,
            profit_factor=summ["profit_factor"],
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            paper_stats={"total_trades": paper_block.total_trades, "expectancy_pct": paper_block.expectancy_pct},
            thresholds=thresholds,
        )

        payload = {
            "symbol": clean_sym,
            "horizon": req.horizon.value,
            "timeframe": req.timeframe,
            "strategy_name": strat.strategy_name,
            "cost_mode": mode,
            "summary": {
                **summ,
                "gross_return_pct": full_sim.get("gross_return_pct", 0.0),
                "total_execution_costs_inr": full_sim.get("total_execution_costs_inr", 0.0),
                "cost_breakdown": full_sim.get("cost_breakdown", {}),
                "max_drawdown_pct": max_dd,
                "sortino_ratio": sortino,
                "calmar_ratio": calmar,
                "gap_through_stop_count": sum(1 for t in trades if t.gap_through_stop),
            },
            **val_res,
            "regime_performance": regime_perf,
            "stock_performance": stock_perf,
            "sector_performance": sector_perf,
            "acceptance_report": acceptance.to_dict(),
        }
        return payload, trades, summ, max_dd, mode, strat.strategy_name

    async with heavy_job_slot(principal, "performance_validate"):
        payload, trades, summ, max_dd, mode, strat_name = await asyncio.to_thread(_validate_sync)

    # Persist BacktestRun + BacktestTrade rows in PostgreSQL when available
    db = await try_get_db_session()
    if db is not None:
        try:
            init_cap = 1_000_000.0
            run_rec = BacktestRun(
                symbol=clean_sym,
                strategy_name=strat_name,
                timeframe=req.timeframe,
                horizon=req.horizon.value,
                initial_capital=init_cap,
                final_capital=round(init_cap * (1.0 + float(summ["net_return_pct"]) / 100.0), 2),
                total_return_pct=float(summ["net_return_pct"]),
                sharpe_ratio=float(summ.get("sharpe_ratio", 0.0)),
                max_drawdown_pct=max_dd,
                win_rate_pct=float(summ["win_rate_pct"]),
                profit_factor=float(summ["profit_factor"]),
                total_trades=int(summ["trades"]),
                parameters={"cost_mode": mode, "exchange": req.exchange},
            )
            db.add(run_rec)
            await db.flush()
            for t in trades[:200]:
                db.add(
                    BacktestTrade(
                        run_id=run_rec.id,
                        side=t.side,
                        entry_time=datetime.fromisoformat(t.entry_time.replace("Z", "+00:00")) if "T" in str(t.entry_time) or " " in str(t.entry_time) else datetime.now(timezone.utc),
                        exit_time=datetime.fromisoformat(t.exit_time.replace("Z", "+00:00")) if t.exit_time else None,
                        entry_price=t.entry_price,
                        exit_price=t.exit_price,
                        quantity=t.quantity,
                        pnl=t.pnl,
                        return_pct=t.return_pct,
                        exit_reason=t.exit_reason,
                    )
                )
            await db.commit()
        except Exception:
            await db.rollback()
        finally:
            await db.close()

    return payload


@router.post("/optimize", dependencies=[Depends(require_auth)])
async def optimize_strategy_optuna(req: OptimizeRunRequest, request: Request) -> Dict[str, Any]:
    """Run Optuna optimization on chronological In-Sample bars, queued per user."""
    principal = getattr(request.state, "principal", "dev-anonymous")
    clean_sym = validate_symbol_input(req.symbol)

    def _opt_sync() -> Dict[str, Any]:
        enriched, ctx = _fetch_enriched_ctx(clean_sym, req.exchange, req.timeframe, req.horizon)
        strats = _signal_service.strategy_registry.list_strategies(horizon=req.horizon.value)
        strat = next((s for s in strats if s.strategy_name == req.strategy_name), None) if req.strategy_name else (strats[0] if strats else None)
        if strat is None:
            raise HTTPException(status_code=404, detail=f"Strategy not found for horizon {req.horizon.value}")

        signals = strat.signal_series(ctx)
        mode = (req.cost_mode or ("INTRADAY" if req.horizon in (HorizonType.SCALPING, HorizonType.INTRADAY) else "DELIVERY")).upper()
        cost_cfg = ExecutionCostConfig(
            mode=mode,
            brokerage_pct=req.brokerage_pct,
            brokerage_cap_inr=req.brokerage_cap_inr,
            half_spread_bps=req.half_spread_bps,
            base_slippage_bps=req.base_slippage_bps,
        )
        thresholds = StrategyAcceptanceThresholds(
            min_net_expectancy_pct=req.min_net_expectancy_pct,
            min_oos_return_pct=req.min_oos_return_pct,
            max_drawdown_pct=req.max_drawdown_pct,
            min_regime_stability_ratio=req.min_regime_stability_ratio,
            min_independent_trades=max(3, min(req.min_independent_trades, 8)),
            max_top2_trade_profit_share=req.max_top2_trade_profit_share,
            require_paper_confirmation=req.require_paper_confirmation,
        )
        return _optimizer.optimize_walk_forward(
            enriched=enriched,
            signals=signals,
            strategy_name=strat.strategy_name,
            horizon=req.horizon.value,
            n_trials=req.n_trials,
            cost_config=cost_cfg,
            acceptance_thresholds=thresholds,
        )

    async with heavy_job_slot(principal, "performance_optimize"):
        return await asyncio.to_thread(_opt_sync)


@router.get("/walkforward-comparison")
async def get_walkforward_comparison(
    request: Request,
    symbols: str = Query("RELIANCE,TCS,HDFCBANK,INFY,DOMS"),
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
) -> Dict[str, Any]:
    """Run honest Before vs After walk-forward OOS comparison across multiple NSE equities."""
    sym_list = [validate_symbol_input(s.strip()) for s in symbols.split(",") if s.strip()][:8]
    if not sym_list:
        raise HTTPException(status_code=400, detail="Provide at least one valid stock symbol.")

    def _run_cmp_sync() -> Dict[str, Any]:
        nifty_rep = _signal_service.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="2y", min_bars=60)
        bench = nifty_rep.cleaned_df if nifty_rep.passed else None
        datasets = []
        for sym in sym_list:
            rep = _signal_service.data_engine.fetch_ohlcv(symbol=sym, timeframe="1d", exchange="NSE", period="2y", min_bars=160)
            if rep.passed and not rep.cleaned_df.empty:
                datasets.append((sym, rep.cleaned_df, bench))
        if not datasets:
            raise HTTPException(status_code=404, detail="Insufficient 2y historical data across requested symbols.")
        return _wf_comparator.run_on_datasets(datasets, horizon=horizon.value)

    client_key = request.client.host if request.client else "anonymous"
    async with heavy_job_slot(client_key, "walkforward_comparison"):
        return await asyncio.to_thread(_run_cmp_sync)


@router.get("/outcomes")
async def get_realized_outcomes(
    horizon: Optional[HorizonType] = Query(None),
    symbol: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=300),
) -> Dict[str, Any]:
    """Return rolling 30d/60d realized outcome analytics, degradation flags, and recent ledger outcomes."""
    ledger = _signal_service.decision_ledger
    analytics = ledger.compute_rolling_outcome_analytics(windows=(30, 60), persist=False)
    degradation = ledger.check_degradation_and_alert(analytics=analytics, alert_engine=None)
    health = ledger.get_health_summary()

    sym_filter = validate_symbol_input(symbol) if symbol else None
    entries = ledger.list_entries(symbol=sym_filter, limit=limit)
    if horizon is not None:
        entries = [e for e in entries if e.get("horizon") == horizon.value]

    return {
        "summary": {
            "total_ledger_entries": health.get("total_ledger_entries", 0),
            "disabled_strategies": health.get("disabled_strategies", {}),
            "retrain_recommended": bool(degradation.get("retrain_recommended", False)),
        },
        "rolling_analytics": analytics,
        "degradation": degradation,
        "recent_outcomes": entries,
    }


@router.post("/outcomes/evaluate")
async def trigger_outcome_evaluation(_: str = Depends(require_auth)) -> Dict[str, Any]:
    """Evaluate open/expired directional ledger signals against latest Bhavcopy/market bars."""
    def _eval_sync() -> Dict[str, Any]:
        ledger = _signal_service.decision_ledger
        eval_res = ledger.evaluate_outcomes_against_market(data_engine=_signal_service.data_engine)
        disable_res = ledger.evaluate_rolling_auto_disable()
        analytics = ledger.compute_rolling_outcome_analytics(windows=(30, 60), persist=True)
        degradation = ledger.check_degradation_and_alert(
            analytics=analytics,
            alert_engine=getattr(_signal_service, "alert_engine", None),
        )
        return {
            "evaluation": eval_res,
            "auto_disable": disable_res,
            "degradation": degradation,
            "rolling_analytics": analytics,
        }

    return await asyncio.to_thread(_eval_sync)
