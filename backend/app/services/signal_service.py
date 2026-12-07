"""Signal & Analysis Orchestration Service uniting all engines, screener, ranking & deduplication."""

import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.engines.alerts.notifier import AlertNotificationEngine, get_shared_alert_engine
from app.engines.backtesting.engine import BacktestingEngine
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.market_intelligence.intelligence import MarketIntelligenceEngine
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.screener.categories import classify_screener_categories
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.screener.screener import StockScreeningEngine
from app.engines.signals.deduplicator import SignalDuplicateController
from app.engines.signals.explainer import AIExplanationEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.registry import StrategyRegistry
from app.engines.strategies.selector import DynamicStrategySelector
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.models.instrument import Instrument
from app.models.signal import TradingSignal
from app.schemas.screener import ExcludedStockOut, ScreenerItem, ScreenerResponse
from app.schemas.signal import (
    BacktestSummaryOut,
    ChartLevelOut,
    ChartMarkerOut,
    ChartOverlaysOut,
    ChartPointOut,
    ChartZoneOut,
    HorizonType,
    MTFAlignmentItem,
    RiskPlanOut,
    SignalAction,
    SignalOut,
    StockAnalysisResponse,
    StrategySetupOut,
)

logger = get_logger(__name__)

HORIZON_DEFAULT_TIMEFRAME: Dict[HorizonType, str] = {
    HorizonType.SCALPING: "5m",
    HorizonType.INTRADAY: "15m",
    HorizonType.SHORT_TERM: "1d",
    HorizonType.SWING: "1d",
}

HORIZON_HOLDING_PERIOD: Dict[HorizonType, str] = {
    HorizonType.SCALPING: "5-30 minutes",
    HorizonType.INTRADAY: "Same-day intraday",
    HorizonType.SHORT_TERM: "2-7 trading days",
    HorizonType.SWING: "1-8 weeks",
}

SECTOR_INDEX_MAP: Dict[str, str] = {
    "Banking": "BANKNIFTY",
    "Financial Services": "NIFTYFINSERVICE",
    "IT": "NIFTYIT",
    "Auto": "NIFTYAUTO",
    "Pharma": "NIFTYPHARMA",
    "FMCG": "NIFTYFMCG",
}


class SignalService:
    """Runs end-to-end multi-engine stock analysis, screening, ranking, explanation & deduplication."""

    def __init__(self) -> None:
        self.data_engine = get_shared_data_engine()
        self.tech_engine = TechnicalAnalysisEngine()
        self.pa_engine = PriceActionEngine()
        self.smc_engine = SmartMoneyConceptsEngine()
        self.ict_engine = ICTStrategyEngine()
        self.intel_engine = MarketIntelligenceEngine()
        self.ml_engine = MLPredictionEngine()
        self.mtf_engine = MultiTimeframeEngine(self.tech_engine)
        self.signal_engine = SignalGenerationEngine()
        self.screener_engine = StockScreeningEngine()
        self.ranking_engine = RiskAdjustedRankingEngine()
        self.explainer = AIExplanationEngine()
        self.duplicate_controller = SignalDuplicateController()
        self.backtester = BacktestingEngine(self.tech_engine)
        self.alert_engine = get_shared_alert_engine()
        self.strategy_registry = StrategyRegistry()
        self.strategy_selector = DynamicStrategySelector()
        self._sector_mom_cache: Dict[str, tuple[float, datetime]] = {}
        self._nifty_cache: Optional[tuple[Optional[pd.DataFrame], datetime]] = None
        self._recent_signals: List[SignalOut] = []

    def _get_cached_nifty_df(self) -> Optional[pd.DataFrame]:
        now = datetime.now(timezone.utc)
        if self._nifty_cache and (now - self._nifty_cache[1]).total_seconds() < 120:
            return self._nifty_cache[0]
        nifty_rep = self.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="6mo", min_bars=25)
        df = nifty_rep.cleaned_df if nifty_rep.passed else None
        self._nifty_cache = (df, now)
        return df

    def _record_recent_signal(self, signal: SignalOut) -> None:
        self._recent_signals.insert(0, signal)
        if len(self._recent_signals) > 60:
            self._recent_signals = self._recent_signals[:60]

    def get_recent_signals(self, symbol: Optional[str] = None, limit: int = 25) -> List[SignalOut]:
        items = self._recent_signals
        if symbol:
            sym_u = symbol.strip().upper()
            items = [s for s in items if s.symbol.upper() == sym_u]
        return items[:limit]

    def _get_sector_momentum_pct(self, sector: Optional[str]) -> float:
        idx_sym = SECTOR_INDEX_MAP.get(sector or "")
        if not idx_sym:
            return 0.0
        now = datetime.now(timezone.utc)
        cached = self._sector_mom_cache.get(idx_sym)
        if cached and (now - cached[1]).total_seconds() < 120:
            return cached[0]
        rep = self.data_engine.fetch_ohlcv(idx_sym, timeframe="1d", period="1mo", min_bars=6)
        if not rep.passed or len(rep.cleaned_df) < 6:
            return 0.0
        c_now = float(rep.cleaned_df["close"].iloc[-1])
        c_prev = float(rep.cleaned_df["close"].iloc[-6])
        val = round(((c_now / c_prev) - 1.0) * 100.0, 2) if c_prev else 0.0
        self._sector_mom_cache[idx_sym] = (val, now)
        return val

    def _analyze_stock_sync(
        self,
        symbol: str,
        horizon: HorizonType,
        tf: str,
        exchange: str,
        include_backtest: bool,
        enforce_freshness: bool,
    ) -> tuple[StockAnalysisResponse, bool, bool]:
        primary_rep = self.data_engine.fetch_ohlcv(
            symbol=symbol,
            timeframe=tf,
            exchange=exchange,
            min_bars=25,
            enforce_freshness=enforce_freshness,
        )
        if not primary_rep.passed or primary_rep.cleaned_df.empty:
            raise ValueError(
                f"Unable to analyze {symbol}: {'; '.join(primary_rep.warnings) or 'No validated market data'}"
            )

        df_primary = primary_rep.cleaned_df
        inst_meta = self.data_engine.get_instrument_meta(symbol, exchange)

        nifty_df = self._get_cached_nifty_df()
        enriched = self.tech_engine.compute_dataframe(df_primary, benchmark_df=nifty_df)
        technical = self.tech_engine.summarize(enriched)
        price_action = self.pa_engine.analyze(enriched)
        smc = self.smc_engine.analyze(enriched)
        ict = self.ict_engine.analyze(enriched)

        regime_info = self.intel_engine.classify_regime(
            self.tech_engine.compute_dataframe(nifty_df) if nifty_df is not None else enriched
        )
        regime = regime_info["regime"]
        sector_mom = self._get_sector_momentum_pct(inst_meta.sector)

        # Fetch all remaining 7 timeframes ONCE instead of duplicated fetches & double MTF calls
        all_seven_tfs = ["1wk", "1d", "1h", "30m", "15m", "5m", "1m"]
        full_mtf_dfs: Dict[str, pd.DataFrame] = {tf: df_primary}
        for full_tf in all_seven_tfs:
            if full_tf not in full_mtf_dfs:
                rep = self.data_engine.fetch_ohlcv(symbol=symbol, timeframe=full_tf, exchange=exchange, min_bars=20)
                if rep.passed:
                    full_mtf_dfs[full_tf] = rep.cleaned_df

        full_eval = self.mtf_engine.evaluate(
            full_mtf_dfs,
            horizon=horizon.value,
            precomputed_enriched={tf: enriched},
            precomputed_summaries={tf: technical},
            precomputed_pa={tf: price_action},
            benchmark_df=nifty_df,
        )
        eval_by_tf = {item["timeframe"]: item for item in full_eval["items"]}
        horizon_tfs = set(self.mtf_engine.HORIZON_TIMEFRAMES.get(horizon.value, ["1d"]))
        mtf_items = [MTFAlignmentItem(**item) for item in full_eval["items"] if item["timeframe"] in horizon_tfs or item["timeframe"] == tf]
        if not mtf_items:
            mtf_items = [MTFAlignmentItem(**item) for item in full_eval["items"]]
        mtf_weights_sum = sum(i.weight for i in mtf_items) or 1.0
        mtf_weighted_score = round(sum(i.score * i.weight for i in mtf_items) / mtf_weights_sum, 2) if mtf_items else float(full_eval["mtf_score"])
        mtf_biases = [i.bias for i in mtf_items if i.bias != "NEUTRAL"]
        mtf_align_q = (
            "STRONG_CONFLUENCE" if len(mtf_biases) >= 2 and len(set(mtf_biases)) == 1
            else ("MODERATE_CONFLUENCE" if abs(mtf_weighted_score) >= 20.0 else ("MIXED_TIMEFRAMES" if len(set(mtf_biases)) > 1 else "NEUTRAL_CONSOLIDATION"))
        )
        mtf_res = {"items": [i.model_dump() for i in mtf_items], "mtf_score": mtf_weighted_score, "alignment_quality": mtf_align_q}

        full_mtf_items: List[MTFAlignmentItem] = []
        for full_tf in all_seven_tfs:
            if full_tf in eval_by_tf:
                raw_item = dict(eval_by_tf[full_tf])
                if raw_item["bias"] == "NEUTRAL":
                    raw_item["bias"] = "SIDEWAYS"
                full_mtf_items.append(MTFAlignmentItem(**raw_item))
            else:
                full_mtf_items.append(
                    MTFAlignmentItem(
                        timeframe=full_tf,
                        role=self.mtf_engine.TIMEFRAME_ROLES.get(full_tf, "SUPPORTING_LAYER"),
                        bias="UNCERTAIN",
                        structure="INSUFFICIENT_BARS",
                        volume_state="UNKNOWN",
                        weight=0.0,
                        score=0.0,
                    )
                )

        ml_pred = self.ml_engine.predict_next(
            enriched_df=enriched,
            horizon=horizon.value,
            technical=technical,
            smc=smc,
            regime_info=regime_info,
            symbol=symbol.upper(),
            use_saved_model=True,
        )
        ml_pred.pop("fitted_bundle", None)
        ml_pred.pop("feature_matrix", None)

        event_flags: List[str] = []
        if inst_meta.fno_ban_active:
            event_flags.append("NSE_FNO_BAN")
        if inst_meta.surveillance_tier != "NONE":
            event_flags.append(inst_meta.surveillance_tier)

        htf_bias = mtf_items[-1].bias if mtf_items else "NEUTRAL"
        strat_ctx = StrategyContext(
            symbol=symbol.upper(),
            timeframe=tf,
            enriched_df=enriched,
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            htf_bias=htf_bias,
            horizon=horizon.value,
            market_regime=regime,
            sector_momentum_pct=sector_mom,
            ml_prob_t1_before_sl=ml_pred.get("prob_target1_before_sl"),
            event_risk_flags=event_flags,
            tick_size=inst_meta.tick_size,
            daily_df=full_mtf_dfs.get("1d"),
            weekly_df=full_mtf_dfs.get("1wk"),
        )
        strat_eval = self.strategy_registry.evaluate_all(strat_ctx, horizon=horizon.value)
        best_setup, ranked_confirmed, selection_rationale = self.strategy_selector.score_and_select(
            confirmed_setups=strat_eval["confirmed"],
            ctx=strat_ctx,
            mtf_score=float(mtf_res["mtf_score"]),
        )
        confirmed_strategies = [StrategySetupOut(**s.__dict__) for s in ranked_confirmed]
        unconfirmed_watch = [StrategySetupOut(**s.__dict__) for s in strat_eval["unconfirmed"]]
        selected_strategy_out = StrategySetupOut(**best_setup.__dict__) if best_setup else None

        chart_overlays = self._build_confirmed_overlays(
            enriched=enriched,
            price_action=price_action,
            smc=smc,
            allow_confirmed=primary_rep.allow_signal_generation and not primary_rep.is_stale,
        )

        avg_turnover_inr = float((df_primary["close"].tail(20) * df_primary["volume"].tail(20)).mean())
        signal = self.signal_engine.generate(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            horizon=horizon,
            timeframe=tf,
            regime=regime,
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            mtf=mtf_res,
            ml=ml_pred,
            best_setup=best_setup.__dict__ if best_setup else None,
            avg_daily_turnover_inr=avg_turnover_inr,
        )

        if not primary_rep.allow_signal_generation or primary_rep.is_stale:
            signal.action = SignalAction.WAIT
            confirmed_strategies = []
            selected_strategy_out = None
            selection_rationale = ["Signal & strategy selection blocked due to stale or invalid data."]
            signal.risk_plan = RiskPlanOut(
                approved=False,
                rejection_reason=f"Signal blocked by Data Quality Engine: {primary_rep.stale_reason or 'Stale data'}",
                entry_price=signal.risk_plan.entry_price,
            )

        # Rank, Explain & Deduplicate final signal
        rank_assess = self.ranking_engine.score(
            action=signal.action,
            regime=regime,
            technical=technical,
            price_action=price_action,
            smc=smc,
            mtf=mtf_res,
            ml=ml_pred,
            selected_strategy=best_setup,
            expected_return_pct=signal.risk_plan.expected_return_pct,
            risk_reward_ratio=signal.risk_plan.risk_reward_ratio,
            avg_daily_turnover_cr=avg_turnover_inr / 1e7,
            sector_momentum_pct=sector_mom,
        )
        strategy_label = best_setup.strategy_name if best_setup else "MULTI_ENGINE_CONFLUENCE"
        inval_cond = (
            best_setup.invalidating_condition
            if best_setup
            else (
                f"Stop-loss breach at ₹{signal.risk_plan.stop_loss}"
                if signal.risk_plan.stop_loss
                else "Thesis invalidated if structure reverses"
            )
        )
        tracked, is_dup = self.duplicate_controller.register_or_deduplicate(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            strategy_name=strategy_label,
            action=signal.action,
            horizon=horizon,
            entry_price=signal.risk_plan.entry_price,
            stop_loss=signal.risk_plan.stop_loss,
            invalidation_condition=inval_cond,
        )

        why_selected = self.explainer.build_why_selected(
            action=signal.action,
            regime=regime,
            technical=technical,
            price_action=price_action,
            smc=smc,
            mtf=mtf_res,
            ml=ml_pred,
            risk_plan=signal.risk_plan,
            selected_strategy=best_setup,
            sector_momentum_pct=sector_mom,
        )

        signal.signal_id = tracked.signal_id
        signal.company_name = inst_meta.name
        signal.strategy_name = strategy_label
        signal.quality_level = rank_assess.quality_level
        signal.prob_target1_before_sl = ml_pred.get("prob_target1_before_sl")
        signal.prediction_uncertainty = ml_pred.get("prediction_uncertainty")
        signal.model_agreement = ml_pred.get("model_agreement")
        signal.expected_holding_period = HORIZON_HOLDING_PERIOD[horizon]
        signal.sector_strength_pct = sector_mom
        signal.relative_strength_pct = float(technical.get("rs_vs_nifty_roc_10", 0.0))
        signal.mtf_alignment_summary = f"{mtf_res['alignment_quality']} ({mtf_res['mtf_score']:+.1f})"
        signal.rationale = why_selected
        signal.invalidation_condition = inval_cond
        signal.signal_status = tracked.status
        signal.is_duplicate = is_dup
        signal.last_data_update = df_primary.index[-1].isoformat()
        signal.expires_at = tracked.expires_at

        backtest_summary = None
        if include_backtest and len(df_primary) >= 50:
            bt = self.backtester.run_ema_momentum_backtest(df_primary)
            backtest_summary = BacktestSummaryOut(
                bars_evaluated=bt["bars_evaluated"],
                total_trades=bt["total_trades"],
                win_rate_pct=bt["win_rate_pct"],
                total_return_pct=bt["total_return_pct"],
                sharpe_ratio=bt["sharpe_ratio"],
                max_drawdown_pct=bt["max_drawdown_pct"],
                profit_factor=bt["profit_factor"],
            )

        if ml_pred.get("bullish_probability") is not None:
            try:
                from app.services.mlops_service import get_shared_mlops_service

                get_shared_mlops_service().record_prediction(
                    symbol=symbol.upper(),
                    horizon=horizon.value,
                    bullish_prob=float(ml_pred["bullish_probability"]),
                    model_agreement=float(ml_pred.get("model_agreement") or 0.5),
                    regime=regime,
                    entry_price=float(technical["close"]),
                    bar_timestamp_iso=str(df_primary.index[-1]),
                )
            except Exception:
                pass

        resp = StockAnalysisResponse(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            horizon=horizon,
            timeframe=tf,
            last_price=float(technical["close"]),
            data_bars=len(df_primary),
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            ml_prediction=ml_pred,
            mtf_alignment=mtf_items,
            full_mtf_alignment=full_mtf_items,
            mtf_weighted_score=float(mtf_res["mtf_score"]),
            mtf_alignment_quality=str(mtf_res["alignment_quality"]),
            signal=signal,
            selected_strategy=selected_strategy_out,
            strategy_selection_rationale=selection_rationale,
            confirmed_strategies=confirmed_strategies,
            unconfirmed_watch=unconfirmed_watch,
            chart_overlays=chart_overlays,
            backtest_summary=backtest_summary,
        )
        return resp, bool(primary_rep.allow_signal_generation), bool(is_dup)

    async def analyze_stock(
        self,
        db: Optional[AsyncSession],
        symbol: str,
        horizon: HorizonType = HorizonType.SHORT_TERM,
        timeframe: Optional[str] = None,
        exchange: str = "NSE",
        include_backtest: bool = True,
        persist_signal: bool = True,
        enforce_freshness: bool = True,
    ) -> StockAnalysisResponse:
        """Execute full quantitative pipeline off event loop with strict invalid/stale-data signal blocking."""
        tf = timeframe or HORIZON_DEFAULT_TIMEFRAME[horizon]
        resp, allow_gen, is_dup = await asyncio.to_thread(
            self._analyze_stock_sync,
            symbol,
            horizon,
            tf,
            exchange,
            include_backtest,
            enforce_freshness,
        )
        if persist_signal and db is not None and allow_gen and not is_dup:
            await self._save_signal(db, symbol, exchange, resp.signal)

        self._record_recent_signal(resp.signal)
        await self.alert_engine.publish_signal_alert(resp.signal)
        return resp

    @staticmethod
    def _build_confirmed_overlays(
        enriched: pd.DataFrame,
        price_action: Dict[str, object],
        smc: Dict[str, object],
        allow_confirmed: bool,
    ) -> ChartOverlaysOut:
        """Assemble strictly confirmed TradingView chart overlay primitives."""
        if not allow_confirmed:
            return ChartOverlaysOut()

        markers = [
            ChartMarkerOut(
                time=int(ev["time"]),
                price=float(ev["price"]),
                label=f"{ev['type']} ({ev['scope'][:3]})",
                direction=str(ev["direction"]),
                confirmed=True,
            )
            for ev in price_action.get("structure_events", [])  # type: ignore[union-attr]
            if ev.get("confirmed")
        ]

        liq_zones: List[ChartLevelOut] = []
        for pool in (
            smc.get("buy_side_liquidity", [])  # type: ignore[operator]
            + smc.get("sell_side_liquidity", [])  # type: ignore[operator]
            + smc.get("equal_highs", [])  # type: ignore[operator]
            + smc.get("equal_lows", [])  # type: ignore[operator]
        ):
            if pool.get("confirmed"):
                liq_zones.append(
                    ChartLevelOut(
                        price=float(pool["price"]),
                        label=str(pool.get("label", "LIQ")),
                        level_type="LIQUIDITY",
                        confirmed=True,
                    )
                )

        fvg_zones = [
            ChartZoneOut(
                low=float(f["low"]),
                high=float(f["high"]),
                midpoint=float(f["consequent_encroachment"]),
                label=f"{f['direction'][:4]} FVG",
                direction=str(f["direction"]),
                time=int(f["time"]),
                confirmed=True,
            )
            for f in smc.get("fvgs", [])  # type: ignore[union-attr]
            if f.get("confirmed") and not f.get("mitigated")
        ]

        obs = [
            ChartZoneOut(
                low=float(ob["zone_low"]),
                high=float(ob["zone_high"]),
                midpoint=round((float(ob["zone_low"]) + float(ob["zone_high"])) / 2.0, 2),
                label=f"{ob['direction'][:4]} {ob['block_type'][:2]}",
                direction=str(ob["direction"]),
                time=int(ob["time"]),
                confirmed=True,
            )
            for ob in (smc.get("order_blocks", []) + smc.get("breaker_blocks", []))  # type: ignore[operator]
            if ob.get("confirmed")
        ]

        sr_levels = [
            ChartLevelOut(
                price=float(lvl["price"]),
                label=f"{lvl['level_type'][:3]} ({lvl['touches']}x)",
                level_type=str(lvl["level_type"]),
                touches=int(lvl.get("touches", 1)),
                role_reversal=bool(lvl.get("role_reversal", False)),
                confirmed=True,
            )
            for lvl in price_action.get("horizontal_levels", [])[:6]  # type: ignore[index]
            if lvl.get("confirmed")
        ]

        avwap_pts = [
            ChartPointOut(time=int(ts.timestamp()), value=round(float(val), 2))
            for ts, val in enriched["anchored_vwap"].tail(180).items()
            if pd.notna(val)
        ]

        return ChartOverlaysOut(
            bos_choch_markers=markers[-8:],
            liquidity_zones=liq_zones[:6],
            fvg_zones=fvg_zones[-4:],
            order_blocks=obs[-4:],
            support_resistance=sr_levels,
            anchored_vwap=avwap_pts,
        )

    async def _save_signal(self, db: AsyncSession, symbol: str, exchange: str, signal) -> None:
        try:
            meta = self.data_engine.get_instrument_meta(symbol, exchange)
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
                strategy_name=signal.strategy_name,
                signal_status=signal.signal_status,
                invalidation_condition=signal.invalidation_condition,
                expires_at=signal.expires_at,
                entry_zone={"range": signal.risk_plan.entry_zone},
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

    def _run_screener_sync(
        self,
        horizon: HorizonType = HorizonType.SHORT_TERM,
        universe: str = "ALL",
        custom_symbols: Optional[List[str]] = None,
        category_filter: Optional[str] = None,
        action_filter: Optional[SignalAction] = None,
        sector_filter: Optional[str] = None,
        market_cap_filter: Optional[str] = None,
        strategy_filter: Optional[str] = None,
        holding_period_filter: Optional[str] = None,
        regime_filter: Optional[str] = None,
        min_expected_return: Optional[float] = None,
        min_rr: Optional[float] = None,
        min_reliability: Optional[float] = None,
        min_rel_volume: Optional[float] = None,
        limit: int = 12,
    ) -> ScreenerResponse:
        """Scan eligible Indian equities via parallel batch fetch, cached benchmarks & fast ML inference."""
        tf = HORIZON_DEFAULT_TIMEFRAME[horizon]
        candidates = StockEligibilityFilter.select_universe(
            registry=self.data_engine.registry,
            universe_preset=universe,
            custom_symbols=custom_symbols,
        )
        # Apply cheap static metadata pre-filters BEFORE scanning universe, NEVER slice [:limit] pre-filter
        if sector_filter:
            sec_l = sector_filter.strip().lower()
            candidates = [c for c in candidates if (c.sector or "").lower() == sec_l]
        if market_cap_filter:
            mc_l = market_cap_filter.strip().lower()
            candidates = [c for c in candidates if (c.market_cap_tier or "").lower() == mc_l]

        nifty_df = self._get_cached_nifty_df()
        regime_info = self.intel_engine.classify_regime(
            self.tech_engine.compute_dataframe(nifty_df) if nifty_df is not None else pd.DataFrame()
        )
        regime = regime_info["regime"]

        batch_items = [(inst.symbol, inst.exchange) for inst in candidates]
        batch_reports = self.data_engine.fetch_batch_ohlcv(
            items=batch_items,
            timeframe=tf,
            min_bars=25,
            enforce_freshness=True,
            max_workers=6,
        )

        items: List[ScreenerItem] = []
        excluded: List[ExcludedStockOut] = []
        category_counts: Dict[str, int] = {}

        for inst in candidates:
            rep = batch_reports[(inst.symbol, inst.exchange)]
            elig = StockEligibilityFilter.check_eligibility(inst, rep, horizon=horizon.value, min_bars=25)
            if not elig.eligible:
                excluded.append(
                    ExcludedStockOut(
                        symbol=inst.symbol,
                        exchange=inst.exchange,
                        reason=elig.reason or "Ineligible",
                    )
                )
                continue

            df = rep.cleaned_df
            enriched = self.tech_engine.compute_dataframe(df, benchmark_df=nifty_df)
            tech = self.tech_engine.summarize(enriched)
            pa = self.pa_engine.analyze(enriched)
            smc = self.smc_engine.analyze(enriched)
            ict = self.ict_engine.analyze(enriched)
            ml = self.ml_engine.predict_next(
                enriched_df=enriched,
                horizon=horizon.value,
                technical=tech,
                smc=smc,
                regime_info=regime_info,
                symbol=inst.symbol,
                use_saved_model=True,
                fast_screener_mode=True,
            )
            ml.pop("fitted_bundle", None)
            ml.pop("feature_matrix", None)

            mtf = self.mtf_engine.evaluate(
                {tf: df},
                horizon=horizon.value,
                precomputed_enriched={tf: enriched},
                precomputed_summaries={tf: tech},
                precomputed_pa={tf: pa},
                benchmark_df=nifty_df,
            )
            sector_mom = self._get_sector_momentum_pct(inst.sector)
            strat_ctx = StrategyContext(
                symbol=inst.symbol,
                timeframe=tf,
                enriched_df=enriched,
                technical=tech,
                price_action=pa,
                smc=smc,
                ict=ict,
                htf_bias=mtf["items"][-1]["bias"] if mtf["items"] else "NEUTRAL",
                horizon=horizon.value,
                market_regime=regime,
                sector_momentum_pct=sector_mom,
                ml_prob_t1_before_sl=ml.get("prob_target1_before_sl"),
                tick_size=inst.tick_size,
            )
            strat_eval = self.strategy_registry.evaluate_all(strat_ctx, horizon=horizon.value)
            best_setup, _, _ = self.strategy_selector.score_and_select(
                confirmed_setups=strat_eval["confirmed"],
                ctx=strat_ctx,
                mtf_score=float(mtf["mtf_score"]),
            )

            sig = self.signal_engine.generate(
                symbol=inst.symbol,
                exchange=inst.exchange,
                horizon=horizon,
                timeframe=tf,
                regime=regime,
                technical=tech,
                price_action=pa,
                smc=smc,
                ict=ict,
                mtf=mtf,
                ml=ml,
                best_setup=best_setup.__dict__ if best_setup else None,
                avg_daily_turnover_inr=elig.avg_daily_turnover_cr * 1e7,
            )

            rank_assess = self.ranking_engine.score(
                action=sig.action,
                regime=regime,
                technical=tech,
                price_action=pa,
                smc=smc,
                mtf=mtf,
                ml=ml,
                selected_strategy=best_setup,
                expected_return_pct=sig.risk_plan.expected_return_pct,
                risk_reward_ratio=sig.risk_plan.risk_reward_ratio,
                avg_daily_turnover_cr=elig.avg_daily_turnover_cr,
                sector_momentum_pct=sector_mom,
            )

            cats = classify_screener_categories(
                df=df,
                action=sig.action,
                horizon=horizon.value,
                ranking_score=rank_assess.ranking_score,
                quality_level=rank_assess.quality_level,
                regime=regime,
                technical=tech,
                price_action=pa,
                smc=smc,
                ict=ict,
                selected_strategy=best_setup,
                risk_reward_ratio=sig.risk_plan.risk_reward_ratio,
                expected_return_pct=sig.risk_plan.expected_return_pct,
            )
            for c in cats:
                category_counts[c] = category_counts.get(c, 0) + 1

            why_selected = self.explainer.build_why_selected(
                action=sig.action,
                regime=regime,
                technical=tech,
                price_action=pa,
                smc=smc,
                mtf=mtf,
                ml=ml,
                risk_plan=sig.risk_plan,
                selected_strategy=best_setup,
                sector_momentum_pct=sector_mom,
            )

            strategy_name = best_setup.strategy_name if best_setup else "MULTI_ENGINE_CONFLUENCE"
            inval_cond = (
                best_setup.invalidating_condition
                if best_setup
                else (
                    f"Stop-loss breach at ₹{sig.risk_plan.stop_loss}"
                    if sig.risk_plan.stop_loss
                    else "Thesis invalidated if structure reverses"
                )
            )
            tracked, is_dup = self.duplicate_controller.register_or_deduplicate(
                symbol=inst.symbol,
                exchange=inst.exchange,
                strategy_name=strategy_name,
                action=sig.action,
                horizon=horizon,
                entry_price=sig.risk_plan.entry_price,
                stop_loss=sig.risk_plan.stop_loss,
                invalidation_condition=inval_cond,
            )

            prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else float(tech["close"])
            chg_pct = ((float(tech["close"]) / prev_close) - 1.0) * 100.0 if prev_close else 0.0
            primary_driver = max(sig.component_scores.items(), key=lambda kv: abs(kv[1]))[0].upper()

            items.append(
                ScreenerItem(
                    signal_id=tracked.signal_id,
                    symbol=inst.symbol,
                    name=inst.name,
                    exchange=inst.exchange,
                    sector=inst.sector,
                    market_cap_tier=inst.market_cap_tier,
                    last_price=float(tech["close"]),
                    change_pct=round(chg_pct, 2),
                    action=sig.action,
                    horizon=horizon,
                    strategy_name=strategy_name,
                    quality_level=rank_assess.quality_level,
                    ranking_score=rank_assess.ranking_score,
                    confidence_score=sig.confidence_score,
                    composite_score=sig.composite_score,
                    entry_price=sig.risk_plan.entry_price,
                    entry_zone=sig.risk_plan.entry_zone,
                    stop_loss=sig.risk_plan.stop_loss,
                    target_1=sig.risk_plan.target_1,
                    target_2=sig.risk_plan.target_2,
                    target_3=sig.risk_plan.target_3,
                    expected_return_pct=sig.risk_plan.expected_return_pct,
                    risk_reward_ratio=sig.risk_plan.risk_reward_ratio,
                    expected_holding_period=HORIZON_HOLDING_PERIOD[horizon],
                    calibrated_ml_probability=ml.get("bullish_probability"),
                    prob_target1_before_sl=ml.get("prob_target1_before_sl"),
                    prediction_uncertainty=ml.get("prediction_uncertainty"),
                    model_agreement=ml.get("model_agreement"),
                    prediction_reliability=ml.get("prediction_reliability"),
                    regime=regime,
                    mtf_alignment_summary=f"{mtf['alignment_quality']} ({mtf['mtf_score']:+.1f})",
                    sector_strength_pct=sector_mom,
                    relative_strength_pct=float(tech.get("rs_vs_nifty_roc_10", 0.0)),
                    relative_volume=float(tech.get("relative_volume", 1.0)),
                    rsi_14=float(tech["rsi_14"]),
                    avg_daily_turnover_cr=elig.avg_daily_turnover_cr,
                    categories=cats,
                    why_selected=why_selected,
                    primary_driver=primary_driver,
                    created_at=tracked.created_at.isoformat(),
                    last_data_update=df.index[-1].isoformat(),
                    expires_at=tracked.expires_at.isoformat(),
                    invalidation_condition=inval_cond,
                    signal_status=tracked.status,
                    is_duplicate=is_dup,
                )
            )

        ranked = self.screener_engine.filter_and_rank(
            items=items,
            action_filter=action_filter,
            category_filter=category_filter,
            sector_filter=sector_filter,
            market_cap_filter=market_cap_filter,
            strategy_filter=strategy_filter,
            holding_period_filter=holding_period_filter,
            regime_filter=regime_filter,
            min_expected_return=min_expected_return,
            min_rr=min_rr,
            min_reliability=min_reliability,
            min_rel_volume=min_rel_volume,
        )

        return ScreenerResponse(
            horizon=horizon,
            timeframe=tf,
            universe=universe,
            category=category_filter,
            scanned_count=len(candidates),
            eligible_count=len(items),
            excluded_count=len(excluded),
            excluded_stocks=excluded,
            category_counts=category_counts,
            generated_at_iso=datetime.now(timezone.utc).isoformat(),
            items=ranked[:limit],
        )

    async def run_screener(
        self,
        horizon: HorizonType = HorizonType.SHORT_TERM,
        universe: str = "ALL",
        custom_symbols: Optional[List[str]] = None,
        category_filter: Optional[str] = None,
        action_filter: Optional[SignalAction] = None,
        sector_filter: Optional[str] = None,
        market_cap_filter: Optional[str] = None,
        strategy_filter: Optional[str] = None,
        holding_period_filter: Optional[str] = None,
        regime_filter: Optional[str] = None,
        min_expected_return: Optional[float] = None,
        min_rr: Optional[float] = None,
        min_reliability: Optional[float] = None,
        min_rel_volume: Optional[float] = None,
        limit: int = 12,
    ) -> ScreenerResponse:
        """Scan eligible Indian equities off the async event loop."""
        return await asyncio.to_thread(
            self._run_screener_sync,
            horizon,
            universe,
            custom_symbols,
            category_filter,
            action_filter,
            sector_filter,
            market_cap_filter,
            strategy_filter,
            holding_period_filter,
            regime_filter,
            min_expected_return,
            min_rr,
            min_reliability,
            min_rel_volume,
            limit,
        )


_SHARED_SIGNAL_SERVICE: Optional[SignalService] = None


def get_shared_signal_service() -> SignalService:
    """Return process-wide SignalService so duplicate tracking & alerts stay unified across routers."""
    global _SHARED_SIGNAL_SERVICE
    if _SHARED_SIGNAL_SERVICE is None:
        _SHARED_SIGNAL_SERVICE = SignalService()
    return _SHARED_SIGNAL_SERVICE
