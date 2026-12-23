"""Screener pipeline runner."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.analysis.snapshot import (
    build_analysis_snapshot,
    get_horizon_profile,
)
from app.engines.data_ingestion.source import supports_live_batch_fetch
from app.engines.screener.categories import classify_screener_categories
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.screener.portfolio_constraints import apply_portfolio_constraints
from app.engines.screener.validation import validate_scan_rows
from app.engines.strategies.base import StrategyContext
from app.schemas.screener import ExcludedStockOut, ScreenerItem, ScreenerResponse
from app.schemas.signal import HorizonType, SignalAction
from app.services.signal_presets import (
    HORIZON_DEFAULT_TIMEFRAME,
    HORIZON_HOLDING_PERIOD,
    classify_decision_tier,
    freshness_state,
    resolve_scanner_preset,
)

logger = get_logger(__name__)


def _filter_rank_and_constrain(
    service,
    items: List[ScreenerItem],
    *,
    closes_by_symbol: Optional[Dict[str, pd.Series]],
    action_filter: Optional[SignalAction],
    category_filter: Optional[str],
    sector_filter: Optional[str],
    market_cap_filter: Optional[str],
    strategy_filter: Optional[str],
    holding_period_filter: Optional[str],
    regime_filter: Optional[str],
    min_expected_return: Optional[float],
    min_rr: Optional[float],
    min_reliability: Optional[float],
    min_rel_volume: Optional[float],
) -> List[ScreenerItem]:
    """Apply user filters, rank candidates, and enforce portfolio correlation/sector caps."""
    ranked = service.screener_engine.filter_and_rank(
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
    return apply_portfolio_constraints(ranked, closes_by_symbol=closes_by_symbol)


def _flush_decision_ledger(service, ledger_pending: List[Any]) -> None:
    """Persist pending screener decisions in one batch write."""
    if not ledger_pending:
        return
    try:
        record_many = getattr(service.decision_ledger, "record_decisions", None)
        if callable(record_many):
            record_many(ledger_pending, data_source="screener_batch")
        else:
            for sig in ledger_pending:
                service.decision_ledger.record_decision(sig, data_source="screener_batch")
    except Exception:
        logger.exception("screener_decision_ledger_write_failed", decisions=len(ledger_pending))


def _enrich_ranked_with_ai(
    service,
    ranked: List[ScreenerItem],
    horizon: HorizonType,
    total_scanned: int,
) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """Fetch cached catalyst sentiment for top candidates and rank them with the LLM ranker."""
    if not ranked:
        return None, []

    top_for_ai = sorted(
        ranked,
        key=lambda x: (
            1 if x.action in (SignalAction.BUY, SignalAction.SELL) else 0,
            float(x.ranking_score or 0.0),
        ),
        reverse=True,
    )[:18]

    def _fetch_cat(it: ScreenerItem) -> tuple[str, Dict[str, Any]]:
        try:
            return it.symbol, service.catalyst_engine.analyze(it.symbol, exchange=it.exchange, use_llm=False)
        except Exception:
            return it.symbol, {}

    cat_by_sym: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(top_for_ai))) as cat_pool:
        for sym_k, cat_res in cat_pool.map(_fetch_cat, top_for_ai):
            cat_by_sym[sym_k] = cat_res

    ai_payload = []
    for it in top_for_ai:
        c_info = cat_by_sym.get(it.symbol, {})
        it.catalyst_sentiment = c_info.get("sentiment_score")
        it.catalyst_event_risk = c_info.get("event_risk")
        ai_payload.append(
            {
                "symbol": it.symbol,
                "action": it.action.value,
                "decision_tier": it.decision_tier,
                "strategy_name": it.strategy_name,
                "ranking_score": it.ranking_score,
                "calibrated_ml_probability": it.calibrated_ml_probability,
                "prob_target1_before_sl": it.prob_target1_before_sl,
                "risk_reward_ratio": it.risk_reward_ratio,
                "mtf_alignment": it.mtf_alignment_summary,
                "rsi_14": it.rsi_14,
                "relative_volume": it.relative_volume,
                "regime": it.regime,
                "catalyst_sentiment": it.catalyst_sentiment,
                "catalyst_event_risk": it.catalyst_event_risk,
                "catalyst_summary": c_info.get("catalyst_summary"),
            }
        )

    llm_rank_res = service.catalyst_engine.rank_screener_candidates(
        ai_payload,
        horizon=horizon.value,
        total_scanned=total_scanned,
    )
    ai_market_summary = llm_rank_res.get("market_summary")
    rank_map = llm_rank_res.get("rankings") or {}
    for it in ranked:
        r_info = rank_map.get(it.symbol.upper())
        if r_info:
            it.ai_rank = r_info.get("ai_rank")
            it.ai_conviction_score = r_info.get("ai_conviction_score")
            it.ai_pick_rationale = r_info.get("ai_pick_rationale")
    ranked.sort(
        key=lambda x: (
            1 if x.action in (SignalAction.BUY, SignalAction.SELL) else 0,
            -(x.ai_rank if x.ai_rank is not None else 9999),
            float(x.ai_conviction_score if x.ai_conviction_score is not None else x.ranking_score),
        ),
        reverse=True,
    )
    ai_top_picks = [
        {
            "symbol": it.symbol,
            "action": it.action.value,
            "ai_rank": it.ai_rank,
            "ai_conviction_score": it.ai_conviction_score,
            "ai_pick_rationale": it.ai_pick_rationale,
            "calibrated_ml_probability": it.calibrated_ml_probability,
            "risk_reward_ratio": it.risk_reward_ratio,
        }
        for it in ranked[:5]
        if it.ai_rank is not None
    ]
    return ai_market_summary, ai_top_picks


def run_screener_sync(
    service,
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
    preset: Optional[str] = None,
    max_deep_candidates: Optional[int] = None,
    cache_only: bool = False,
) -> Optional[ScreenerResponse]:
    """Scan eligible Indian equities via parallel batch fetch, cached benchmarks & fast ML inference.

    With cache_only=True, return the cached result or None on a miss. No scan is started.
    """
    t_scan_start = time.perf_counter()
    resolved = resolve_scanner_preset(
        preset,
        horizon=horizon,
        action_filter=action_filter,
        regime_filter=regime_filter,
        min_expected_return=min_expected_return,
        min_rr=min_rr,
        min_reliability=min_reliability,
        min_rel_volume=min_rel_volume,
    )
    horizon = resolved["horizon"]
    action_filter = resolved["action_filter"]
    regime_filter = resolved["regime_filter"]
    min_expected_return = resolved["min_expected_return"]
    min_rr = resolved["min_rr"]
    min_reliability = resolved["min_reliability"]
    min_rel_volume = resolved["min_rel_volume"]
    minervini_only = bool(resolved.get("minervini_only", False))
    consolidation_only = bool(resolved.get("consolidation_only", False))

    tf = HORIZON_DEFAULT_TIMEFRAME[horizon]
    unmocked_batch = supports_live_batch_fetch(service.data_engine)
    candidates = StockEligibilityFilter.select_universe(
        registry=service.data_engine.registry,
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

    use_funnel = len(candidates) > 80
    settings = get_settings()
    if max_deep_candidates is not None:
        # An explicit cap from the caller (e.g. the lightweight dashboard preview) must
        # override the universe floor; otherwise a 20-symbol preview still runs 80+.
        deep_cap = max(1, int(max_deep_candidates))
        MAX_STAGE2_DEEP = deep_cap
    else:
        deep_cap = max(1, int(settings.SCREENER_MAX_DEEP_CANDIDATES))
        MAX_STAGE2_DEEP = max(deep_cap, 300 if universe.upper() == "NIFTY300" else 80)
    cache_key = (
        horizon.value,
        universe.upper(),
        tuple(sorted(custom_symbols or [])),
        (sector_filter or "").strip().lower(),
        (market_cap_filter or "").strip().lower(),
        (action_filter.value if (use_funnel and action_filter is not None) else ""),
        (category_filter.upper() if (use_funnel and category_filter) else ""),
        (preset or "").strip().lower(),
        minervini_only,
        consolidation_only,
        int(MAX_STAGE2_DEEP),
    )
    now_utc = datetime.now(timezone.utc)
    if unmocked_batch and cache_key in service._screener_scan_cache:
        cached_at, bundle = service._screener_scan_cache[cache_key]
        if (now_utc - cached_at).total_seconds() < 300.0:
            ranked = _filter_rank_and_constrain(
                service,
                bundle["items"],
                closes_by_symbol=bundle.get("closes"),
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
            ranked = apply_portfolio_constraints(ranked, closes_by_symbol=bundle.get("closes"))
            ai_market_summary, ai_top_picks = _enrich_ranked_with_ai(
                service, ranked, horizon=horizon, total_scanned=len(candidates)
            )
            return ScreenerResponse(
                horizon=horizon,
                timeframe=tf,
                universe=universe,
                category=category_filter,
                scanned_count=bundle["scanned_count"],
                eligible_count=bundle["eligible_count"],
                excluded_count=len(bundle["excluded"]),
                excluded_stocks=bundle["excluded"],
                category_counts=bundle["category_counts"],
                generated_at_iso=now_utc.isoformat(),
                items=ranked[:limit],
                near_misses=bundle.get("near_misses", []),
                validation=bundle.get("validation"),
                gate_histogram=bundle.get("gate_histogram", {}),
                ai_market_summary=ai_market_summary,
                ai_top_picks=ai_top_picks,
            )
    if cache_only:
        return None

    batch_items = [(inst.symbol, inst.exchange) for inst in candidates]
    profile = get_horizon_profile(horizon.value)

    # Warm the benchmark regime + sector momentum benchmarks concurrently with the
    # (much longer) universe fetch instead of paying for them one-by-one afterwards.
    sector_names = sorted({inst.sector for inst in candidates if inst.sector})

    def _load_benchmark() -> tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        bench_df = service._get_cached_nifty_df()
        bench_regime = service.intel_engine.classify_regime(
            service.tech_engine.compute_dataframe(bench_df) if bench_df is not None else pd.DataFrame()
        )
        return bench_df, bench_regime

    prewarm_pool = ThreadPoolExecutor(
        max_workers=max(1, min(settings.SCREENER_FETCH_WORKERS, len(sector_names) + 1))
    )
    sector_futs = [prewarm_pool.submit(service._get_sector_momentum_pct, sec) for sec in sector_names]
    bench_fut = prewarm_pool.submit(_load_benchmark)
    try:
        batch_reports = service.data_engine.fetch_batch_ohlcv(
            items=batch_items,
            timeframe=profile["timeframe"],
            period=profile["period"],
            min_bars=profile["min_bars"],
            enforce_freshness=True,
            max_workers=settings.SCREENER_FETCH_WORKERS,
        )
        nifty_df, regime_info = bench_fut.result()
        for fut in sector_futs:
            fut.result()
    finally:
        prewarm_pool.shutdown(wait=True)

    logger.info(
        "screener_fetch_complete",
        horizon=horizon.value,
        timeframe=profile["timeframe"],
        candidates=len(batch_items),
        seconds=round(time.perf_counter() - t_scan_start, 1),
    )

    regime = regime_info["regime"]
    breadth_pct = service._get_cached_breadth_pct()

    excluded: List[ExcludedStockOut] = []
    stage1_eligible: List[tuple] = []

    def _stage1_eval(inst):
        rep = batch_reports[(inst.symbol, inst.exchange)]
        elig = StockEligibilityFilter.check_eligibility(inst, rep, horizon=horizon.value, min_bars=25)
        if not elig.eligible:
            return (inst, elig, None, None, 0.0, 0.0, 0.0)
        df = rep.cleaned_df
        if minervini_only:
            from app.engines.screener.minervini import evaluate_minervini_trend_template

            mv = evaluate_minervini_trend_template(df)
            if not mv["passed"]:
                elig.eligible = False
                elig.reason = f"Minervini Trend Template: {mv['reason']}"
                return (inst, elig, None, None, 0.0, 0.0, 0.0)
        if consolidation_only:
            from app.engines.screener.consolidation import detect_consolidation_breakout

            cb = detect_consolidation_breakout(df)
            if not cb["is_consolidating"]:
                elig.eligible = False
                elig.reason = "Consolidation range not met"
                return (inst, elig, None, None, 0.0, 0.0, 0.0)
        # Cheap stage-1 features only: full technical enrichment runs just for the
        # top deep candidates below, not every symbol in the universe.
        tech = service.tech_engine.stage1_screen_features(df)
        roc10 = float(tech.get("roc_10", 0.0))
        rel_vol = float(tech.get("relative_volume", 1.0))
        adx = float(tech.get("adx_14", 15.0))
        rsi = float(tech.get("rsi_14", 50.0))
        trend_dir = 1.0 if tech.get("trend") == "BULLISH" else (-1.0 if tech.get("trend") == "BEARISH" else 0.0)
        bull_score = roc10 * 2.0 + trend_dir * 8.0 + (rsi - 50.0) * 0.25 + min(rel_vol, 4.0) * 6.0 + adx * 0.25
        bear_score = -roc10 * 2.0 - trend_dir * 8.0 + (50.0 - rsi) * 0.25 + min(rel_vol, 4.0) * 6.0 + adx * 0.25
        activity_score = abs(roc10) * 1.5 + min(rel_vol, 6.0) * 14.0 + min(elig.avg_daily_turnover_cr, 500.0) * 0.03
        return (inst, elig, df, tech, bull_score, bear_score, activity_score)

    stage1_workers = max(1, min(settings.SCREENER_STAGE1_WORKERS, len(candidates)))
    t_stage1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=stage1_workers) as pool:
        for res1 in pool.map(_stage1_eval, candidates):
            inst, elig, enriched, tech, bull_s, bear_s, act_s = res1
            if not elig.eligible or enriched is None or tech is None:
                excluded.append(
                    ExcludedStockOut(
                        symbol=inst.symbol,
                        exchange=inst.exchange,
                        reason=elig.reason or "Ineligible",
                    )
                )
            else:
                stage1_eligible.append((inst, elig, enriched, tech, bull_s, bear_s, act_s))
    stage1_seconds = time.perf_counter() - t_stage1

    # Two-Stage Screener Funnel: for broad universes, select the top balanced candidates
    # for the full AI/ML evaluation. The cap is configurable because every stock above it
    # can never produce a signal, however good its setup is. `MAX_STAGE2_DEEP` was resolved
    # above and is part of the cache key.
    if len(stage1_eligible) > MAX_STAGE2_DEEP:
        seen_deep: set[tuple[str, str]] = set()
        promoted: List[tuple] = []

        def _add_top(sorted_rows: List[tuple], cap: int) -> None:
            added = 0
            for row in sorted_rows:
                if len(promoted) >= MAX_STAGE2_DEEP:
                    break
                key = (row[0].symbol, row[0].exchange)
                if key in seen_deep:
                    continue
                seen_deep.add(key)
                promoted.append(row)
                added += 1
                if added >= cap or len(promoted) >= MAX_STAGE2_DEEP:
                    break

        by_bull = sorted(stage1_eligible, key=lambda r: r[4], reverse=True)
        by_bear = sorted(stage1_eligible, key=lambda r: r[5], reverse=True)
        by_act = sorted(stage1_eligible, key=lambda r: r[6], reverse=True)

        side_share = (
            max(2, MAX_STAGE2_DEEP // 4)
            if MAX_STAGE2_DEEP < 32
            else max(32, MAX_STAGE2_DEEP // 4)
        )
        if action_filter == SignalAction.BUY:
            _add_top(by_bull, max(60, side_share))
            _add_top(by_act, MAX_STAGE2_DEEP)
        elif action_filter == SignalAction.SELL:
            _add_top(by_bear, max(60, side_share))
            _add_top(by_act, MAX_STAGE2_DEEP)
        else:
            _add_top(by_bull, side_share)
            _add_top(by_bear, side_share)
            _add_top(by_act, MAX_STAGE2_DEEP)
        deep_candidates = promoted
    else:
        deep_candidates = stage1_eligible

    t_deep_enrich = time.perf_counter()
    if deep_candidates:
        # Full technical enrichment is expensive; only the shortlisted deep candidates
        # need every indicator for the canonical analysis snapshot.
        def _enrich_deep(row):
            inst, elig, raw_df, _light_tech, bull_s, bear_s, act_s = row
            enriched = service.tech_engine.compute_dataframe(raw_df, benchmark_df=nifty_df)
            tech = service.tech_engine.summarize(enriched)
            return (inst, elig, enriched, tech, bull_s, bear_s, act_s)

        with ThreadPoolExecutor(
            max_workers=max(1, min(settings.SCREENER_STAGE1_WORKERS, len(deep_candidates)))
        ) as pool:
            deep_candidates = list(pool.map(_enrich_deep, deep_candidates))
    deep_enrich_seconds = time.perf_counter() - t_deep_enrich

    t_cross = time.perf_counter()
    if deep_candidates and tf == "1d":
        cs_panel = {
            row[0].symbol: row[2]
            for row in deep_candidates
            if row[2] is not None and not row[2].empty
        }
        cs_secs = {row[0].symbol: str(row[0].sector or "Unknown") for row in deep_candidates}
        cs_enriched = service.ml_engine.feature_engineer.enrich_cross_sectional_panel(cs_panel, cs_secs)
        deep_candidates = [
            (row[0], row[1], cs_enriched.get(row[0].symbol, row[2]), row[3], row[4], row[5], row[6])
            for row in deep_candidates
        ]
    cross_seconds = time.perf_counter() - t_cross

    def _stage2_eval(row):
        inst, elig, stage1_enriched, stage1_tech, _, _, _ = row
        # Same canonical snapshot the stock-detail page uses, fed by the batch report.
        # The benchmark regime and the stage-1 technical summary are computed once per
        # scan instead of once per symbol.
        snapshot = build_analysis_snapshot(
            service.data_engine,
            inst.symbol,
            horizon.value,
            exchange=inst.exchange,
            preloaded_report=batch_reports[(inst.symbol, inst.exchange)],
            benchmark_df=nifty_df,
            sector_momentum_pct=service._get_sector_momentum_pct(inst.sector),
            preloaded_enriched=stage1_enriched,
            preloaded_technical=stage1_tech,
            preloaded_regime_info=regime_info,
        )
        df = snapshot.primary_df
        enriched = snapshot.enriched
        tech = snapshot.technical
        pa, smc, ict = snapshot.price_action, snapshot.smc, snapshot.ict
        mtf = snapshot.mtf
        sector_mom = snapshot.sector_momentum_pct
        ev_flags = list(snapshot.event_risk_flags)

        strat_ctx = StrategyContext(
            symbol=inst.symbol,
            timeframe=snapshot.timeframe,
            enriched_df=enriched,
            technical=tech,
            price_action=pa,
            smc=smc,
            ict=ict,
            htf_bias=snapshot.htf_bias,
            horizon=horizon.value,
            market_regime=snapshot.regime,
            sector_momentum_pct=sector_mom,
            ml_prob_t1_before_sl=None,
            event_risk_flags=ev_flags,
            tick_size=snapshot.tick_size,
            daily_df=snapshot.daily_df,
            weekly_df=snapshot.weekly_df,
        )

        # Same meta-labeling candidate set as the stock-detail path.
        candidate_series = service.strategy_registry.candidate_series(strat_ctx, horizon=horizon.value)

        ml = service.ml_engine.predict_next(
            enriched_df=enriched,
            horizon=horizon.value,
            technical=tech,
            smc=smc,
            regime_info=snapshot.regime_info,
            symbol=inst.symbol,
            use_saved_model=True,
            fast_screener_mode=True,
            candidate_series=candidate_series,
        )
        ml.pop("fitted_bundle", None)
        ml.pop("feature_matrix", None)
        strat_ctx.ml_prob_t1_before_sl = ml.get("prob_target1_before_sl")

        strat_eval = service.strategy_registry.evaluate_all(strat_ctx, horizon=horizon.value)
        best_setup, _, _ = service.strategy_selector.score_and_select(
            confirmed_setups=strat_eval["confirmed"],
            ctx=strat_ctx,
            mtf_score=float(mtf["mtf_score"]),
        )
        if best_setup is None and strat_eval.get("ideas"):
            best_setup, _, _ = service.strategy_selector.score_and_select(
                confirmed_setups=strat_eval["ideas"],
                ctx=strat_ctx,
                mtf_score=float(mtf["mtf_score"]),
            )

        sig = service.signal_engine.generate(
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
            avg_daily_turnover_inr=snapshot.avg_daily_turnover_inr,
            event_risk_flags=ev_flags,
            market_breadth_pct=breadth_pct,
        )
        if not snapshot.allow_signal_generation or snapshot.is_stale:
            sig.action = SignalAction.WAIT
            sig.risk_plan.approved = False
            sig.risk_plan.rejection_reason = (
                f"Signal blocked by Data Quality Engine: {snapshot.stale_reason or 'Stale or UNAVAILABLE data'}"
            )
            sig.blocking_reasons.append(
                f"Stale/invalid data: {snapshot.stale_reason or 'Stale or UNAVAILABLE data'}"
            )
        # Capture generator-level blocks before arbitration appends its own stage lines.
        pre_arbitration_blocks = list(sig.blocking_reasons)
        # Same single adjudicator as the stock-detail path.
        service.arbiter.arbitrate(
            symbol=inst.symbol,
            exchange=inst.exchange,
            horizon=horizon.value,
            candidate_action=sig.action,
            confidence=sig.confidence_score,
            regime=regime,
            htf_bias=snapshot.htf_bias,
            signal=sig,
            setup=best_setup.__dict__ if best_setup else None,
            technical=tech,
            ml=ml,
            is_stale=bool(snapshot.is_stale),
            price=float(tech.get("close") or 0.0),
            # One direction-memory write for the whole scan (see flush below).
            persist=False,
        )

        beta_gate_failed = any(
            g.get("gate") == "MARKET_BETA_ALPHA" and not g.get("passed", True)
            for g in (sig.entry_quality_gates or [])
        )
        fb_mult, _ = service.decision_ledger.get_strategy_feedback_multiplier(
            horizon=horizon.value,
            strategy_name=best_setup.strategy_name if best_setup else "UNCONFIRMED",
            regime=regime,
            model_version=ml.get("model_version"),
        )
        rank_assess = service.ranking_engine.score(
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
            avg_daily_turnover_cr=snapshot.avg_daily_turnover_inr / 1e7,
            sector_momentum_pct=sector_mom,
            risk_approved=sig.risk_plan.approved,
            suppress_stock_rs=beta_gate_failed,
            feedback_multiplier=fb_mult,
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
        why_selected = service.explainer.build_why_selected(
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
            blocking_reasons=sig.blocking_reasons,
            entry_type=sig.entry_type,
            beta_adjusted_alpha_pct=sig.beta_adjusted_alpha_pct,
        )
        return (
            inst,
            elig,
            df,
            tech,
            ml,
            mtf,
            sector_mom,
            best_setup,
            sig,
            rank_assess,
            cats,
            why_selected,
            pre_arbitration_blocks,
        )

    deep_bundles: List[tuple] = []
    t_stage2 = time.perf_counter()
    if deep_candidates:
        stage2_workers = max(1, min(settings.SCREENER_STAGE2_WORKERS, len(deep_candidates)))

        def _safe_stage2_eval(row):
            inst = row[0]
            try:
                return _stage2_eval(row)
            except Exception as exc:
                logger.warning(
                    "screener_stage2_symbol_failed",
                    symbol=getattr(inst, "symbol", "?"),
                    horizon=horizon.value,
                    error=f"{type(exc).__name__}: {exc}",
                )
                return None

        with ThreadPoolExecutor(max_workers=stage2_workers) as pool:
            for b in pool.map(_safe_stage2_eval, deep_candidates):
                if b is not None:
                    deep_bundles.append(b)
        # Direction memory was updated in RAM by every symbol; write it once here.
        service.arbiter.flush()
    stage2_seconds = time.perf_counter() - t_stage2
    logger.info(
        "screener_stage_timing",
        horizon=horizon.value,
        stage1_seconds=round(stage1_seconds, 1),
        deep_enrich_seconds=round(deep_enrich_seconds, 1),
        cross_section_seconds=round(cross_seconds, 1),
        stage2_seconds=round(stage2_seconds, 1),
        deep_candidates=len(deep_candidates),
    )

    items: List[ScreenerItem] = []
    category_counts: Dict[str, int] = {}
    # Read the ledger once per scan. Looking it up per symbol loaded the whole 11 MB
    # ledger again for every candidate, which was the bulk of a scan's wall time.
    previous_by_key: Dict[tuple, Dict[str, Any]] = {}
    list_entries = getattr(service.decision_ledger, "list_entries", None)
    if callable(list_entries):
        try:
            for entry in list_entries(limit=10_000):
                previous_by_key.setdefault(
                    (str(entry.get("symbol", "")).upper(), str(entry.get("horizon", ""))),
                    entry,
                )
        except Exception as exc:
            logger.debug("screener_ledger_preload_skipped", error=str(exc))
    ledger_pending: List[SignalOut] = []

    for (
        inst,
        elig,
        df,
        tech,
        ml,
        mtf,
        sector_mom,
        best_setup,
        sig,
        rank_assess,
        cats,
        why_selected,
        pre_arbitration_blocks,
    ) in deep_bundles:
        for c in cats:
            category_counts[c] = category_counts.get(c, 0) + 1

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
        tracked, is_dup = service.duplicate_controller.register_or_deduplicate(
            symbol=inst.symbol,
            exchange=inst.exchange,
            strategy_name=strategy_name,
            action=sig.action,
            horizon=horizon,
            entry_price=sig.risk_plan.entry_price,
            stop_loss=sig.risk_plan.stop_loss,
            invalidation_condition=inval_cond,
        )
        sig.signal_id = tracked.signal_id
        sig.strategy_id = strategy_name
        sig.strategy_name = strategy_name
        sig.decision_tier, sig.idea_direction = classify_decision_tier(
            sig.action, best_setup, pre_arbitration_blocks, sig.stage_trace
        )
        sig.last_data_update = df.index[-1].isoformat()
        rep = batch_reports[(inst.symbol, inst.exchange)]
        rep_stale, rep_delayed, rep_label = freshness_state(rep)
        sig.is_stale = rep_stale
        sig.is_delayed_data = rep_delayed
        sig.data_freshness_label = rep_label
        # The ledger is optional for callers that only need a scan result; skip the
        # gate-cleared comparison when it does not expose its history.
        previous = previous_by_key.get((inst.symbol.upper(), horizon.value))
        previous_stage = str(((previous or {}).get("arbitration") or {}).get("blocked_stage") or "")
        passed_stages = {
            str(trace.get("stage"))
            for trace in (sig.stage_trace or [])
            if trace.get("passed") and not trace.get("skipped")
        }
        if (
            previous_stage
            and previous_stage in passed_stages
            and service.portfolio_service.is_watched(inst.symbol, inst.exchange)
        ):
            service.alert_engine.record_in_app_event(
                {
                    "alert_id": f"GATE-{inst.exchange}-{inst.symbol}-{horizon.value}-{previous_stage}-{sig.last_data_update}",
                    "event_type": "GATE_CLEARED",
                    "severity": "INFO",
                    "title": f"{inst.symbol}: {previous_stage} gate cleared",
                    "message": f"{inst.symbol} {horizon.value} moved past {previous_stage}. Current decision: {sig.action.value}.",
                    "symbol": inst.symbol,
                    "exchange": inst.exchange,
                    "horizon": horizon.value,
                    "cleared_gate": previous_stage,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "acknowledged": False,
                }
            )
        sig.model_version = ml.get("model_version")
        sig.model_scope = ml.get("model_scope")
        ledger_pending.append(sig)

        try:
            from app.services.mlops_service import get_shared_mlops_service

            scr_gate_map = {
                str(g.get("gate")): {"passed": bool(g.get("passed")), "reason": str(g.get("reason", ""))}
                for g in (sig.entry_quality_gates or [])
                if g.get("gate")
            }
            get_shared_mlops_service().record_opportunity(
                symbol=inst.symbol,
                exchange=inst.exchange,
                horizon=horizon.value,
                timeframe=tf,
                bar_timestamp_iso=str(df.index[-1]),
                entry_price=float(tech["close"]),
                bullish_prob=float(ml["bullish_probability"]) if ml.get("bullish_probability") is not None else None,
                base_rate=float(ml["positive_rate"]) if ml.get("positive_rate") is not None else None,
                model_version=str(ml.get("model_version") or "unavailable"),
                model_scope=str(ml.get("model_scope") or "unavailable"),
                model_agreement=float(ml["model_agreement"]) if ml.get("model_agreement") is not None else None,
                regime=str(sig.regime or regime),
                sector=str(inst.sector or "Unknown"),
                decision_tier=sig.decision_tier,
                action=sig.action.value,
                strategy_name=sig.strategy_id or sig.strategy_name or "MULTI_ENGINE_CONFLUENCE",
                gate_results=scr_gate_map,
                feature_snapshot=ml.get("latest_feature_snapshot"),
                stop_loss=sig.risk_plan.stop_loss,
                target_1=sig.risk_plan.target_1,
                target_2=sig.risk_plan.target_2,
            )
        except Exception as exc:
            logger.warning(
                "screener_mlops_opportunity_record_failed",
                symbol=inst.symbol,
                exchange=inst.exchange,
                error=str(exc),
            )

        prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else float(tech["close"])
        chg_pct = ((float(tech["close"]) / prev_close) - 1.0) * 100.0 if prev_close else 0.0
        primary_driver = (
            max(sig.component_scores.items(), key=lambda kv: abs(kv[1]))[0].upper()
            if sig.component_scores
            else "NONE"
        )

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
                decision_tier=sig.decision_tier,
                near_miss_score=sum(
                    1
                    for trace in (sig.stage_trace or [])
                    if trace.get("passed") and not trace.get("skipped")
                )
                + sum(1 for gate in (sig.entry_quality_gates or []) if gate.get("passed")),
                failed_gate=next(
                    (
                        str(failure)
                        for failure in (
                            (best_setup.historical_performance or {}).get("edge_failures") or []
                            if sig.decision_tier == "IDEA" and best_setup
                            else []
                        )
                    ),
                    next(
                        (
                            str(trace.get("detail"))
                            for trace in (sig.stage_trace or [])
                            if not trace.get("passed") and not trace.get("skipped")
                        ),
                        next(iter(sig.reasons_block or sig.blocking_reasons or []), None),
                    ),
                ),
                horizon=horizon,
                strategy_name=strategy_name,
                quality_level=rank_assess.quality_level,
                ranking_score=rank_assess.ranking_score,
                expected_value_pct=rank_assess.expected_value_pct,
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
                calibrated_ml_probability=ml.get("bullish_probability") if ml.get("production_ready") is True else None,
                prob_target1_before_sl=ml.get("prob_target1_before_sl") if ml.get("production_ready") is True else None,
                prediction_uncertainty=ml.get("prediction_uncertainty") if ml.get("production_ready") is True else None,
                model_agreement=ml.get("model_agreement") if ml.get("production_ready") is True else None,
                prediction_reliability=ml.get("prediction_reliability") if ml.get("production_ready") is True else None,
                model_version=str(ml.get("model_version")) if ml.get("model_version") else None,
                model_scope=str(ml.get("model_scope")) if ml.get("model_scope") else None,
                ml_production_ready=ml.get("production_ready") is True,
                **(
                    lambda ev: {
                        "evidence_sample_size": ev[0],
                        "evidence_ci_low_pct": ev[1],
                        "evidence_ci_high_pct": ev[2],
                    }
                )(
                    service.decision_ledger.get_strategy_evidence_context(
                        horizon=horizon.value,
                        strategy_name=strategy_name,
                        regime=regime,
                    )
                ),
                expected_return_p10=ml.get("expected_return_p10"),
                expected_return_p50=ml.get("expected_return_p50"),
                expected_return_p90=ml.get("expected_return_p90"),
                uncertainty_width=ml.get("uncertainty_width"),
                calibration_regime_bucket=ml.get("calibration_regime_bucket"),
                calibration_method=ml.get("calibration_method"),
                regime=regime,
                mtf_alignment_summary=f"{mtf['alignment_quality']} ({mtf['mtf_score']:+.1f})",
                entry_type=sig.entry_type,
                entry_quality_gates=sig.entry_quality_gates,
                beta_adjusted_alpha_pct=sig.beta_adjusted_alpha_pct,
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
                reasons_pass=list(sig.reasons_pass),
                reasons_block=list(sig.reasons_block),
                stage_trace=[dict(t) for t in (getattr(sig, "stage_trace", None) or [])],
                lifecycle_state=sig.lifecycle_state,
                is_duplicate=is_dup,
                is_delayed_data=rep_delayed,
                is_stale=rep_stale,
                data_freshness_label=rep_label,
            )
        )

    _flush_decision_ledger(service, ledger_pending)

    # Close series for the correlation guard: same bars the items were scored on.
    closes_by_symbol = {
        sym: rep.cleaned_df["close"]
        for (sym, _ex), rep in batch_reports.items()
        if getattr(rep, "cleaned_df", None) is not None and not rep.cleaned_df.empty
    }

    eligible_total = len(stage1_eligible)
    # Validate the rows this scan produced before anyone acts on them.
    validation = validate_scan_rows(items, scanned_count=len(candidates), eligible_count=eligible_total)
    gate_histogram: Dict[str, int] = {}
    for item in items:
        stage = next(
            (str(trace.get("stage")) for trace in item.stage_trace if not trace.get("passed") and not trace.get("skipped")),
            "UPSTREAM_WAIT" if item.action == SignalAction.WAIT else "CLEARED",
        )
        gate_histogram[stage] = gate_histogram.get(stage, 0) + 1
    logger.info(
        "screener_data_validation",
        horizon=horizon.value,
        status=validation["status"],
        rows=validation["items_checked"],
        checks_passed=validation["checks_passed"],
        checks_failed=validation["checks_failed"],
    )
    near_misses = service.screener_engine.filter_and_rank(
        items=items,
        action_filter=SignalAction.WAIT,
    )
    near_misses.sort(
        key=lambda item: (item.near_miss_score, item.ranking_score),
        reverse=True,
    )
    near_misses = near_misses[:10]
    if unmocked_batch and eligible_total > 0:
        if len(service._screener_scan_cache) >= 24:
            oldest = next(iter(service._screener_scan_cache))
            service._screener_scan_cache.pop(oldest, None)
        service._screener_scan_cache[cache_key] = (
            datetime.now(timezone.utc),
            {
                "items": items,
                "excluded": excluded,
                "category_counts": category_counts,
                "scanned_count": len(candidates),
                "eligible_count": eligible_total,
                "closes": closes_by_symbol,
                "validation": validation,
                "gate_histogram": gate_histogram,
                "near_misses": near_misses,
            },
        )

    ranked = _filter_rank_and_constrain(
        service,
        items,
        closes_by_symbol=closes_by_symbol,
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

    ai_market_summary, ai_top_picks = _enrich_ranked_with_ai(
        service, ranked, horizon=horizon, total_scanned=len(candidates)
    )

    logger.info(
        "screener_scan_complete",
        horizon=horizon.value,
        candidates=len(candidates),
        eligible=eligible_total,
        seconds=round(time.perf_counter() - t_scan_start, 1),
    )

    return ScreenerResponse(
        horizon=horizon,
        timeframe=tf,
        universe=universe,
        category=category_filter,
        scanned_count=len(candidates),
        eligible_count=eligible_total,
        excluded_count=len(excluded),
        excluded_stocks=excluded,
        category_counts=category_counts,
        generated_at_iso=datetime.now(timezone.utc).isoformat(),
        items=ranked[:limit],
        near_misses=near_misses,
        validation=validation,
        gate_histogram=gate_histogram,
        ai_market_summary=ai_market_summary,
        ai_top_picks=ai_top_picks,
    )

