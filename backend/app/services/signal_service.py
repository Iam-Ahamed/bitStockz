"""Signal & Analysis Orchestration Service uniting all engines, screener, ranking & deduplication."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.alerts.notifier import AlertNotificationEngine, get_shared_alert_engine
from app.engines.arbitration import SignalArbiter
from app.engines.analysis.snapshot import (
    DIAGNOSTIC_TIMEFRAMES,
    build_analysis_snapshot,
    get_horizon_profile,
)
from app.engines.backtesting.engine import BacktestingEngine
from app.engines.data_ingestion.event_guard import EventAndCorporateActionGuard
from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
from app.engines.data_ingestion.source import supports_live_batch_fetch
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.market_intelligence.intelligence import MarketIntelligenceEngine
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.screener.categories import classify_screener_categories
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.screener.portfolio_constraints import apply_portfolio_constraints
from app.engines.screener.ranking import RiskAdjustedRankingEngine
from app.engines.screener.screener import StockScreeningEngine
from app.engines.screener.validation import validate_scan_rows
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
from app.services.decision_ledger import get_shared_decision_ledger
from app.services.portfolio_service import get_shared_portfolio_service
from app.services.state_store import get_state_store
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


def classify_decision_tier(
    action: SignalAction,
    setup: Any,
    pre_arbitration_blocks: List[str],
    stage_trace: Optional[List[Dict[str, Any]]],
) -> tuple[str, Optional[str]]:
    """Return (decision_tier, idea_direction) for one adjudicated candidate.

    An IDEA is a real setup that failed only the statistical confirmation stage (SETUP).
    If any other gate (data, HTF, trigger, risk, model) blocked it, it stays a WAIT.
    """
    if action in (SignalAction.BUY, SignalAction.SELL):
        return action.value, None
    failed_stages = {
        str(trace.get("stage"))
        for trace in (stage_trace or [])
        if not trace.get("passed") and not trace.get("skipped")
    }
    idea_ok = (
        setup is not None
        and bool((getattr(setup, "historical_performance", None) or {}).get("idea_eligible"))
        and not pre_arbitration_blocks
        and failed_stages <= {"SETUP"}
    )
    if not idea_ok:
        return "WAIT", None
    return "IDEA", getattr(setup, "direction", None)


class StrategyOwnershipError(RuntimeError):
    """Raised when more than one strategy would own the entry/stop/target levels of a signal.

    This is a hard contract of the arbitration layer (one strategy owns the levels), so it
    must never be swallowed by an ``assert`` that ``python -O`` would strip away.
    """


def assert_strategy_ownership(signal, selected_strategy_name: str) -> None:
    """Enforce that the signal, its risk plan and the selected setup name one strategy.

    Raises :class:`StrategyOwnershipError` instead of asserting, so the guarantee survives
    optimised (``python -O``) builds where ``assert`` statements are removed entirely.
    """
    if signal.strategy_id != selected_strategy_name:
        raise StrategyOwnershipError(
            f"Strategy mismatch: signal.strategy_id={signal.strategy_id} != selected={selected_strategy_name}"
        )
    if signal.risk_plan.strategy_id != selected_strategy_name:
        raise StrategyOwnershipError(
            f"RiskPlan mismatch: risk_plan.strategy_id={signal.risk_plan.strategy_id} "
            f"!= selected={selected_strategy_name}"
        )


# Providers that only serve end-of-day bars. Their signals are delayed data, never live.
DELAYED_PROVIDER_TOKENS: tuple[str, ...] = ("yfinance", "yahoo", "bhavcopy", "udiff", "nse_eod")


def freshness_state(
    report: Any = None, meta: Optional[Dict[str, Any]] = None
) -> tuple[bool, bool, str]:
    """Return ``(is_stale, is_delayed, label)`` for one symbol's data.

    One rule for every scan path: a stale report is ``STALE_BLOCKED``; bars from a delayed
    EOD provider (yfinance / NSE bhavcopy) are ``DELAYED_EOD``; only a live broker feed is
    ``LIVE``. ``report`` is a ``ValidationReport``; ``meta`` is a ``last_fetch_meta`` dict.
    """
    meta = meta or {}
    provider = str(
        getattr(report, "source_provider", "") or meta.get("provider_name", "") or ""
    ).lower()
    declared = str(
        getattr(report, "freshness_status", "") or meta.get("freshness_status", "") or ""
    ).upper()
    is_stale = bool(getattr(report, "is_stale", False) or meta.get("is_stale", False))
    is_delayed = (
        is_stale
        or any(token in provider for token in DELAYED_PROVIDER_TOKENS)
        or "DELAYED" in declared
        or "HISTORICAL" in declared
        or "EOD" in declared
    )
    label = "STALE_BLOCKED" if is_stale else ("DELAYED_EOD" if is_delayed else "LIVE")
    return is_stale, is_delayed, label


# Derived, never hand-maintained: the canonical snapshot owns the horizon -> timeframe map.
HORIZON_DEFAULT_TIMEFRAME: Dict[HorizonType, str] = {
    h: str(get_horizon_profile(h.value)["timeframe"]) for h in HorizonType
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

# Phase 5 scanner presets: named filter bundles over the same canonical pipeline.
# A preset only fills arguments the caller left unset; ``horizon`` is always applied
# because the preset name implies the holding period.
SCANNER_PRESETS: Dict[str, Dict[str, Any]] = {
    "INTRADAY_MOMENTUM": {
        "horizon": HorizonType.INTRADAY,
        "min_rel_volume": 1.5,
        "min_rr": 1.5,
    },
    "BREAKOUT_WATCH": {
        "min_rr": 1.8,
        "min_rel_volume": 1.3,
    },
    "PULLBACK_BUYS": {
        "action": SignalAction.BUY,
        "min_rr": 1.5,
    },
    "MEAN_REVERSION": {
        "regime": "SIDEWAYS_MARKET",
        "min_rr": 1.5,
    },
    "SWING_LEADERS": {
        "horizon": HorizonType.SWING,
        "min_expected_return": 3.0,
        "min_rr": 1.8,
    },
    "HIGH_PROBABILITY_ONLY": {
        "min_reliability": 0.60,
        "min_rr": 1.8,
    },
}


def resolve_scanner_preset(
    preset: Optional[str],
    *,
    horizon: HorizonType,
    action_filter: Optional[SignalAction],
    regime_filter: Optional[str],
    min_expected_return: Optional[float],
    min_rr: Optional[float],
    min_reliability: Optional[float],
    min_rel_volume: Optional[float],
) -> Dict[str, Any]:
    """Merge a named preset into scan arguments (explicit args always win)."""
    cfg = SCANNER_PRESETS.get((preset or "").strip().upper())
    if not cfg:
        return {
            "horizon": horizon,
            "action_filter": action_filter,
            "regime_filter": regime_filter,
            "min_expected_return": min_expected_return,
            "min_rr": min_rr,
            "min_reliability": min_reliability,
            "min_rel_volume": min_rel_volume,
        }
    return {
        "horizon": cfg.get("horizon", horizon),
        "action_filter": action_filter if action_filter is not None else cfg.get("action"),
        "regime_filter": regime_filter if regime_filter is not None else cfg.get("regime"),
        "min_expected_return": (
            min_expected_return if min_expected_return is not None else cfg.get("min_expected_return")
        ),
        "min_rr": min_rr if min_rr is not None else cfg.get("min_rr"),
        "min_reliability": (
            min_reliability if min_reliability is not None else cfg.get("min_reliability")
        ),
        "min_rel_volume": min_rel_volume if min_rel_volume is not None else cfg.get("min_rel_volume"),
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
        # Exactly one adjudicated signal per (symbol, horizon): chain + hysteresis + lifecycle.
        self.arbiter = SignalArbiter()
        self.screener_engine = StockScreeningEngine()
        self.ranking_engine = RiskAdjustedRankingEngine()
        self.explainer = AIExplanationEngine()
        self.duplicate_controller = SignalDuplicateController()
        self.backtester = BacktestingEngine(self.tech_engine)
        self.alert_engine = get_shared_alert_engine()
        self.decision_ledger = get_shared_decision_ledger()
        self.portfolio_service = get_shared_portfolio_service()
        self.event_guard = EventAndCorporateActionGuard()
        self.strategy_registry = StrategyRegistry()
        self.strategy_selector = DynamicStrategySelector()
        self._sector_mom_cache: Dict[str, tuple[float, datetime]] = {}
        self._nifty_cache: Optional[tuple[Optional[pd.DataFrame], datetime]] = None
        self._breadth_cache: Optional[tuple[float, datetime]] = None
        self._screener_scan_cache: Dict[tuple, tuple[datetime, dict]] = {}
        # One lock per identical scan request so concurrent callers share the work.
        self._scan_locks: Dict[tuple, asyncio.Lock] = {}
        self._recent_signals: List[SignalOut] = []
        # Recent signals are shared state: API and workers must see the same feed.
        self._recent_store = get_state_store(
            "recent_signals", Path(__file__).resolve().parents[2] / "data" / "recent_signals.json"
        )

    def clear_screener_cache(self) -> int:
        """Invalidate cached screener scan bundles after market data refresh."""
        n = len(self._screener_scan_cache)
        self._screener_scan_cache.clear()
        self._sector_mom_cache.clear()
        self._nifty_cache = None
        self._breadth_cache = None
        # New bars means new inputs, so frozen predictions must not survive the refresh.
        self.ml_engine.clear_prediction_cache()
        return n

    def _get_cached_breadth_pct(self) -> float:
        """Compute advancing % breadth across synced NSE universe or NIFTY bellwethers (120s cache)."""
        now = datetime.now(timezone.utc)
        if self._breadth_cache and (now - self._breadth_cache[1]).total_seconds() < 120:
            return self._breadth_cache[0]
        if not supports_live_batch_fetch(self.data_engine):
            return 50.0
        quotes = self.data_engine.bhavcopy_store.get_latest_quotes()
        if quotes:
            changes = [float(q["change_pct"]) for q in quotes.values() if q.get("change_pct") is not None]
            if changes:
                pct = round((sum(1 for c in changes if c > 0) / len(changes)) * 100.0, 1)
                self._breadth_cache = (pct, now)
                return pct
        self._breadth_cache = (50.0, now)
        return 50.0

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
        try:
            self._recent_store.write(
                {"signals": [s.model_dump(mode="json") for s in self._recent_signals]}
            )
        except Exception as exc:
            logger.debug("recent_signal_persist_skipped", error=str(exc))

    def _hydrate_recent_signals(self) -> None:
        """Load the shared recent-signal feed when this process has not seen one yet."""
        try:
            payload = self._recent_store.read() or {}
        except Exception as exc:
            logger.debug("recent_signal_hydrate_skipped", error=str(exc))
            return
        restored: List[SignalOut] = []
        for rec in payload.get("signals", [])[:60]:
            try:
                restored.append(SignalOut.model_validate(rec))
            except Exception:
                continue
        if restored:
            self._recent_signals = restored

    def get_recent_signals(self, symbol: Optional[str] = None, limit: int = 25) -> List[SignalOut]:
        if not self._recent_signals:
            self._hydrate_recent_signals()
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
        # Sector momentum uses 1-month daily bars, so a 15-minute TTL is still fresh. The old
        # 120 s TTL expired during a single long scan and re-fetched every sector index again.
        if cached and (now - cached[1]).total_seconds() < 900:
            return cached[0]
        rep = self.data_engine.fetch_ohlcv(idx_sym, timeframe="1d", period="1mo", min_bars=6)
        if not rep.passed or len(rep.cleaned_df) < 6:
            # Remember the neutral fallback too, or every later call retries the failing
            # provider again (one scan used to log ~100 failed attempts).
            self._sector_mom_cache[idx_sym] = (0.0, now)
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
        include_diagnostics: bool = False,
    ) -> tuple[StockAnalysisResponse, bool, bool]:
        nifty_df = self._get_cached_nifty_df()
        inst_meta = self.data_engine.get_instrument_meta(symbol, exchange)

        # ONE canonical snapshot owns lookback, timeframe set, resampling & features.
        snapshot = build_analysis_snapshot(
            self.data_engine,
            symbol,
            horizon.value,
            exchange=exchange,
            enforce_freshness=enforce_freshness,
            include_diagnostics=include_diagnostics,
            benchmark_df=nifty_df,
            sector_momentum_pct=self._get_sector_momentum_pct(inst_meta.sector),
            timeframe_override=tf,
        )
        df_primary = snapshot.primary_df
        enriched = snapshot.enriched
        technical = snapshot.technical
        price_action = snapshot.price_action
        smc = snapshot.smc
        ict = snapshot.ict
        regime_info = snapshot.regime_info
        regime = snapshot.regime
        sector_mom = snapshot.sector_momentum_pct
        inst_meta = snapshot.inst_meta
        allow_gen = snapshot.allow_signal_generation
        is_stale = snapshot.is_stale
        stale_reason = snapshot.stale_reason

        mtf_res = {
            "items": [dict(item) for item in snapshot.mtf_items],
            # Same key shape as the screener path so every consumer (entry-quality gates,
            # ranking, explanation) sees an identical MTF contract on both paths.
            "all_items": [dict(item) for item in snapshot.mtf.get("all_items", snapshot.mtf_items)],
            "mtf_score": snapshot.mtf_score,
            "alignment_quality": snapshot.alignment_quality,
            "lower_tf_warnings": list(snapshot.mtf.get("lower_tf_warnings", [])),
        }
        mtf_items = [MTFAlignmentItem(**item) for item in mtf_res["items"]]

        full_eval = snapshot.full_mtf
        eval_by_tf = {
            item["timeframe"]: item for item in full_eval.get("all_items", full_eval.get("items", []))
        }

        full_mtf_items: List[MTFAlignmentItem] = []
        for full_tf in DIAGNOSTIC_TIMEFRAMES:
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

        event_flags: List[str] = []
        if inst_meta.fno_ban_active:
            event_flags.append("NSE_FNO_BAN")
        if inst_meta.surveillance_tier != "NONE":
            event_flags.append(inst_meta.surveillance_tier)
        guard_res = self.event_guard.evaluate(symbol=symbol.upper(), df=df_primary)
        event_flags.extend(guard_res.get("event_risk_flags", []))
        event_flags = list(dict.fromkeys(event_flags))

        htf_bias = snapshot.htf_bias
        strat_ctx = StrategyContext(
            symbol=symbol.upper(),
            timeframe=snapshot.timeframe,
            enriched_df=enriched,
            technical=technical,
            price_action=price_action,
            smc=smc,
            ict=ict,
            htf_bias=htf_bias,
            horizon=horizon.value,
            market_regime=regime,
            sector_momentum_pct=sector_mom,
            ml_prob_t1_before_sl=None,
            event_risk_flags=event_flags,
            tick_size=inst_meta.tick_size,
            daily_df=snapshot.daily_df,
            weekly_df=snapshot.weekly_df,
        )

        # Meta-labeling: the deterministic rules propose the candidate set, the ML layer
        # judges P(target before stop) for those candidates only.
        candidate_series = self.strategy_registry.candidate_series(strat_ctx, horizon=horizon.value)

        ml_pred = self.ml_engine.predict_next(
            enriched_df=enriched,
            horizon=horizon.value,
            technical=technical,
            smc=smc,
            regime_info=regime_info,
            symbol=symbol.upper(),
            use_saved_model=True,
            # Same rule as the screener: infer from a promoted bundle, do not train a
            # throwaway model here.  Otherwise this path sees a probability the scan has
            # no access to, and the two pages disagree on the same symbol.
            fast_screener_mode=not bool(get_settings().ML_ON_DEMAND_TRAINING),
            candidate_series=candidate_series,
        )
        ml_pred.pop("fitted_bundle", None)
        ml_pred.pop("feature_matrix", None)
        strat_ctx.ml_prob_t1_before_sl = ml_pred.get("prob_target1_before_sl")
        strat_eval = self.strategy_registry.evaluate_all(strat_ctx, horizon=horizon.value)
        best_setup, ranked_confirmed, selection_rationale = self.strategy_selector.score_and_select(
            confirmed_setups=strat_eval["confirmed"],
            ctx=strat_ctx,
            mtf_score=float(mtf_res["mtf_score"]),
        )
        if best_setup is None and strat_eval.get("ideas"):
            best_setup, _, idea_rationale = self.strategy_selector.score_and_select(
                confirmed_setups=strat_eval["ideas"],
                ctx=strat_ctx,
                mtf_score=float(mtf_res["mtf_score"]),
            )
            selection_rationale = idea_rationale + ["Displayed as IDEA: historical sample is not yet adequate for BUY confirmation."]
        confirmed_strategies = [StrategySetupOut(**s.__dict__) for s in ranked_confirmed]
        unconfirmed_watch = [StrategySetupOut(**s.__dict__) for s in strat_eval["unconfirmed"]]
        selected_strategy_out = StrategySetupOut(**best_setup.__dict__) if best_setup else None

        chart_overlays = self._build_confirmed_overlays(
            enriched=enriched,
            price_action=price_action,
            smc=smc,
            allow_confirmed=allow_gen and not is_stale,
        )

        avg_turnover_inr = snapshot.avg_daily_turnover_inr
        breadth_pct = self._get_cached_breadth_pct()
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
            event_risk_flags=event_flags,
            market_breadth_pct=breadth_pct,
        )

        if not allow_gen or is_stale:
            signal.action = SignalAction.WAIT
            confirmed_strategies = []
            selected_strategy_out = None
            selection_rationale = ["Signal & strategy selection blocked due to stale or invalid data."]
            signal.blocking_reasons.append(f"Stale/invalid data: {stale_reason or 'Stale data'}")
            signal.risk_plan = RiskPlanOut(
                approved=False,
                rejection_reason=f"Signal blocked by Data Quality Engine: {stale_reason or 'Stale data'}",
                risk_reasons=list(signal.blocking_reasons),
                entry_price=signal.risk_plan.entry_price,
            )

        # Capture generator-level blocks before arbitration appends its own stage lines.
        pre_arbitration_blocks = list(signal.blocking_reasons)

        # Phase 2: ONE adjudicated signal per (symbol, horizon) — chain, hysteresis & lifecycle.
        self.arbiter.arbitrate(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            horizon=horizon.value,
            candidate_action=signal.action,
            confidence=signal.confidence_score,
            regime=regime,
            htf_bias=htf_bias,
            signal=signal,
            setup=best_setup.__dict__ if best_setup else None,
            technical=technical,
            ml=ml_pred,
            is_stale=bool(is_stale),
            price=float(technical.get("close") or 0.0),
        )
        signal.decision_tier, signal.idea_direction = classify_decision_tier(
            signal.action, best_setup, pre_arbitration_blocks, signal.stage_trace
        )

        # Runtime invariant: single selected strategy object across all panels.
        # Raised as an explicit exception (never ``assert``) so the contract survives
        # ``python -O`` builds, where asserts are stripped and would silently vanish.
        if selected_strategy_out is not None and signal.action != SignalAction.WAIT:
            assert_strategy_ownership(signal, selected_strategy_out.strategy_name)

        # Rank, Explain & Deduplicate final signal
        beta_gate_failed = any(
            g.get("gate") == "MARKET_BETA_ALPHA" and not g.get("passed", True)
            for g in (signal.entry_quality_gates or [])
        )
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
            risk_approved=signal.risk_plan.approved,
            suppress_stock_rs=beta_gate_failed,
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
            blocking_reasons=signal.blocking_reasons,
            entry_type=signal.entry_type,
            beta_adjusted_alpha_pct=signal.beta_adjusted_alpha_pct,
        )

        signal.signal_id = tracked.signal_id
        signal.company_name = inst_meta.name
        signal.strategy_id = strategy_label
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
        meta = self.data_engine.last_fetch_meta or {}
        meta_prov = str(meta.get("provider_name", "")).lower()
        _, is_delayed, freshness_label = freshness_state(None, meta)
        is_delayed = bool(is_delayed or is_stale)
        signal.is_stale = bool(is_stale)
        signal.is_delayed_data = bool(is_delayed)
        signal.data_freshness_label = (
            "STALE_BLOCKED" if is_stale else ("DELAYED_EOD" if is_delayed else freshness_label)
        )
        signal.last_data_update = df_primary.index[-1].isoformat()
        signal.expires_at = tracked.expires_at

        try:
            self.decision_ledger.record_decision(signal, data_source=meta_prov or "yfinance")
        except Exception as exc:
            logger.debug("decision_ledger_record_skipped", symbol=symbol, error=str(exc))

        backtest_summary = None
        if include_backtest and len(df_primary) >= 50:
            bt = None
            if best_setup is not None:
                strat_obj = next(
                    (s for s in self.strategy_registry.list_strategies() if s.strategy_name == best_setup.strategy_name),
                    None,
                )
                if strat_obj is not None:
                    sig_ser = strat_obj.signal_series(strat_ctx)
                    sim = self.backtester.run_signal_series_backtest(
                        enriched=enriched,
                        signals=sig_ser,
                        strategy_name=best_setup.strategy_name,
                        horizon=horizon.value,
                    )
                    bt = self.backtester.summarize_simulation(sim, len(enriched))
            if bt is None:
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

        try:
            from app.services.mlops_service import get_shared_mlops_service

            gate_map = {
                str(g.get("gate")): {"passed": bool(g.get("passed")), "reason": str(g.get("reason", ""))}
                for g in (signal.entry_quality_gates or [])
                if g.get("gate")
            }
            get_shared_mlops_service().record_opportunity(
                symbol=symbol.upper(),
                exchange=exchange.upper(),
                horizon=horizon.value,
                timeframe=tf,
                bar_timestamp_iso=str(df_primary.index[-1]),
                entry_price=float(technical["close"]),
                bullish_prob=float(ml_pred["bullish_probability"]) if ml_pred.get("bullish_probability") is not None else None,
                base_rate=float(ml_pred["positive_rate"]) if ml_pred.get("positive_rate") is not None else None,
                model_version=str(ml_pred.get("model_version") or "unavailable"),
                model_scope=str(ml_pred.get("model_scope") or "unavailable"),
                model_agreement=float(ml_pred["model_agreement"]) if ml_pred.get("model_agreement") is not None else None,
                regime=regime,
                sector=str(getattr(inst, "sector", None) or "Unknown") if "inst" in locals() else None,
                decision_tier=signal.decision_tier,
                action=signal.action.value,
                strategy_name=signal.strategy_id or signal.strategy_name or "MULTI_ENGINE_CONFLUENCE",
                gate_results=gate_map,
                feature_snapshot=ml_pred.get("latest_feature_snapshot"),
                stop_loss=signal.risk_plan.stop_loss,
                target_1=signal.risk_plan.target_1,
                target_2=signal.risk_plan.target_2,
            )
        except Exception as exc:
            logger.warning("mlops_opportunity_record_failed", symbol=symbol, error=str(exc))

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
        return resp, bool(allow_gen), bool(is_dup)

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
        include_diagnostics: bool = False,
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
            include_diagnostics,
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
        preset: Optional[str] = None,
        max_deep_candidates: Optional[int] = None,
    ) -> ScreenerResponse:
        """Scan eligible Indian equities via parallel batch fetch, cached benchmarks & fast ML inference."""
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

        tf = HORIZON_DEFAULT_TIMEFRAME[horizon]
        unmocked_batch = supports_live_batch_fetch(self.data_engine)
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

        use_funnel = len(candidates) > 80
        cache_key = (
            horizon.value,
            universe.upper(),
            tuple(sorted(custom_symbols or [])),
            (sector_filter or "").strip().lower(),
            (market_cap_filter or "").strip().lower(),
            (action_filter.value if (use_funnel and action_filter is not None) else ""),
            (category_filter.upper() if (use_funnel and category_filter) else ""),
        )
        now_utc = datetime.now(timezone.utc)
        if unmocked_batch and cache_key in self._screener_scan_cache:
            cached_at, bundle = self._screener_scan_cache[cache_key]
            if (now_utc - cached_at).total_seconds() < 300.0:
                ranked = self.screener_engine.filter_and_rank(
                    items=bundle["items"],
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
                )

        batch_items = [(inst.symbol, inst.exchange) for inst in candidates]
        profile = get_horizon_profile(horizon.value)

        # Warm the benchmark regime + sector momentum benchmarks concurrently with the
        # (much longer) universe fetch instead of paying for them one-by-one afterwards.
        sector_names = sorted({inst.sector for inst in candidates if inst.sector})
        settings = get_settings()
        prewarm_pool = ThreadPoolExecutor(
            max_workers=max(1, min(settings.SCREENER_FETCH_WORKERS, len(sector_names) + 1))
        )
        sector_futs = [prewarm_pool.submit(self._get_sector_momentum_pct, sec) for sec in sector_names]
        nifty_fut = prewarm_pool.submit(self._get_cached_nifty_df)
        try:
            batch_reports = self.data_engine.fetch_batch_ohlcv(
                items=batch_items,
                timeframe=profile["timeframe"],
                period=profile["period"],
                min_bars=profile["min_bars"],
                enforce_freshness=True,
                max_workers=settings.SCREENER_FETCH_WORKERS,
            )
            nifty_df = nifty_fut.result()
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

        regime_info = self.intel_engine.classify_regime(
            self.tech_engine.compute_dataframe(nifty_df) if nifty_df is not None else pd.DataFrame()
        )
        regime = regime_info["regime"]
        breadth_pct = self._get_cached_breadth_pct()

        excluded: List[ExcludedStockOut] = []
        stage1_eligible: List[tuple] = []

        def _stage1_eval(inst):
            rep = batch_reports[(inst.symbol, inst.exchange)]
            elig = StockEligibilityFilter.check_eligibility(inst, rep, horizon=horizon.value, min_bars=25)
            if not elig.eligible:
                return (inst, elig, None, None, 0.0, 0.0, 0.0)
            df = rep.cleaned_df
            enriched = self.tech_engine.compute_dataframe(df, benchmark_df=nifty_df)
            tech = self.tech_engine.summarize(enriched)
            roc10 = float(tech.get("roc_10", 0.0))
            rel_vol = float(tech.get("relative_volume", 1.0))
            adx = float(tech.get("adx_14", 15.0))
            rsi = float(tech.get("rsi_14", 50.0))
            trend_dir = 1.0 if tech.get("trend") == "BULLISH" else (-1.0 if tech.get("trend") == "BEARISH" else 0.0)
            bull_score = roc10 * 2.0 + trend_dir * 8.0 + (rsi - 50.0) * 0.25 + min(rel_vol, 4.0) * 6.0 + adx * 0.25
            bear_score = -roc10 * 2.0 - trend_dir * 8.0 + (50.0 - rsi) * 0.25 + min(rel_vol, 4.0) * 6.0 + adx * 0.25
            activity_score = abs(roc10) * 1.5 + min(rel_vol, 6.0) * 14.0 + min(elig.avg_daily_turnover_cr, 500.0) * 0.03
            return (inst, elig, enriched, tech, bull_score, bear_score, activity_score)

        stage1_workers = max(1, min(settings.SCREENER_STAGE1_WORKERS, len(candidates)))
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

        # Two-Stage Screener Funnel: for broad universes, select the top balanced candidates
        # for the full AI/ML evaluation. The cap is configurable because every stock above it
        # can never produce a signal, however good its setup is.
        deep_cap = int(
            max_deep_candidates
            or get_settings().SCREENER_MAX_DEEP_CANDIDATES
        )
        MAX_STAGE2_DEEP = max(deep_cap, 80)
        if len(stage1_eligible) > MAX_STAGE2_DEEP:
            seen_deep: set[tuple[str, str]] = set()
            promoted: List[tuple] = []

            def _add_top(sorted_rows: List[tuple], cap: int) -> None:
                added = 0
                for row in sorted_rows:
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

            side_share = max(32, MAX_STAGE2_DEEP // 4)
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

        def _stage2_eval(row):
            inst, elig, stage1_enriched, _stage1_tech, _, _, _ = row
            # Same canonical snapshot the stock-detail page uses, fed by the batch report.
            snapshot = build_analysis_snapshot(
                self.data_engine,
                inst.symbol,
                horizon.value,
                exchange=inst.exchange,
                preloaded_report=batch_reports[(inst.symbol, inst.exchange)],
                benchmark_df=nifty_df,
                sector_momentum_pct=self._get_sector_momentum_pct(inst.sector),
                preloaded_enriched=stage1_enriched,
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
            candidate_series = self.strategy_registry.candidate_series(strat_ctx, horizon=horizon.value)

            ml = self.ml_engine.predict_next(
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

            strat_eval = self.strategy_registry.evaluate_all(strat_ctx, horizon=horizon.value)
            best_setup, _, _ = self.strategy_selector.score_and_select(
                confirmed_setups=strat_eval["confirmed"],
                ctx=strat_ctx,
                mtf_score=float(mtf["mtf_score"]),
            )
            if best_setup is None and strat_eval.get("ideas"):
                best_setup, _, _ = self.strategy_selector.score_and_select(
                    confirmed_setups=strat_eval["ideas"],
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
                avg_daily_turnover_inr=snapshot.avg_daily_turnover_inr,
                event_risk_flags=ev_flags,
                market_breadth_pct=breadth_pct,
            )
            # Capture generator-level blocks before arbitration appends its own stage lines.
            pre_arbitration_blocks = list(sig.blocking_reasons)
            # Same single adjudicator as the stock-detail path.
            self.arbiter.arbitrate(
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
            )

            beta_gate_failed = any(
                g.get("gate") == "MARKET_BETA_ALPHA" and not g.get("passed", True)
                for g in (sig.entry_quality_gates or [])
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
                avg_daily_turnover_cr=snapshot.avg_daily_turnover_inr / 1e7,
                sector_momentum_pct=sector_mom,
                risk_approved=sig.risk_plan.approved,
                suppress_stock_rs=beta_gate_failed,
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
        if deep_candidates:
            stage2_workers = max(1, min(settings.SCREENER_STAGE2_WORKERS, len(deep_candidates)))
            with ThreadPoolExecutor(max_workers=stage2_workers) as pool:
                for b in pool.map(_stage2_eval, deep_candidates):
                    deep_bundles.append(b)

        items: List[ScreenerItem] = []
        category_counts: Dict[str, int] = {}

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
            list_entries = getattr(self.decision_ledger, "list_entries", None)
            previous = (
                next(
                    (
                        entry
                        for entry in list_entries(symbol=inst.symbol, limit=20)
                        if entry.get("horizon") == horizon.value
                    ),
                    None,
                )
                if callable(list_entries)
                else None
            )
            previous_stage = str(((previous or {}).get("arbitration") or {}).get("blocked_stage") or "")
            passed_stages = {
                str(trace.get("stage"))
                for trace in (sig.stage_trace or [])
                if trace.get("passed") and not trace.get("skipped")
            }
            if (
                previous_stage
                and previous_stage in passed_stages
                and self.portfolio_service.is_watched(inst.symbol, inst.exchange)
            ):
                self.alert_engine.record_in_app_event(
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
            try:
                self.decision_ledger.record_decision(sig, data_source="screener_batch")
            except Exception:
                logger.exception(
                    "screener_decision_ledger_write_failed",
                    symbol=inst.symbol,
                    exchange=inst.exchange,
                    signal_id=sig.signal_id,
                )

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
                    calibrated_ml_probability=ml.get("bullish_probability"),
                    prob_target1_before_sl=ml.get("prob_target1_before_sl"),
                    prediction_uncertainty=ml.get("prediction_uncertainty"),
                    model_agreement=ml.get("model_agreement"),
                    prediction_reliability=ml.get("prediction_reliability"),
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
        near_misses = self.screener_engine.filter_and_rank(
            items=items,
            action_filter=SignalAction.WAIT,
        )
        near_misses.sort(
            key=lambda item: (item.near_miss_score, item.ranking_score),
            reverse=True,
        )
        near_misses = near_misses[:10]
        if unmocked_batch:
            if len(self._screener_scan_cache) >= 24:
                oldest = next(iter(self._screener_scan_cache))
                self._screener_scan_cache.pop(oldest, None)
            self._screener_scan_cache[cache_key] = (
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
        ranked = apply_portfolio_constraints(ranked, closes_by_symbol=closes_by_symbol)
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
        preset: Optional[str] = None,
        max_deep_candidates: Optional[int] = None,
    ) -> ScreenerResponse:
        """Scan eligible Indian equities off the async event loop."""
        # Single-flight: on the first page load the dashboard summary and the screener tab
        # request the same NIFTY50 short-term scan at the same time. Without this lock both
        # miss the scan cache and the whole universe is scanned twice. The second caller now
        # waits and then reads the timed scan cache, so the work happens once.
        scan_key = (
            horizon.value,
            universe.upper(),
            tuple(sorted(custom_symbols or [])),
            category_filter,
            action_filter.value if action_filter is not None else "",
            (sector_filter or "").strip().lower(),
            (market_cap_filter or "").strip().lower(),
            strategy_filter,
            holding_period_filter,
            regime_filter,
            min_expected_return,
            min_rr,
            min_reliability,
            min_rel_volume,
            preset,
        )
        lock = self._scan_locks.get(scan_key)
        if lock is None:
            if len(self._scan_locks) >= 32:
                self._scan_locks.pop(next(iter(self._scan_locks)), None)
            lock = self._scan_locks[scan_key] = asyncio.Lock()
        async with lock:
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
                preset,
                max_deep_candidates,
            )


_SHARED_SIGNAL_SERVICE: Optional[SignalService] = None


def get_shared_signal_service() -> SignalService:
    """Return process-wide SignalService so duplicate tracking & alerts stay unified across routers."""
    global _SHARED_SIGNAL_SERVICE
    if _SHARED_SIGNAL_SERVICE is None:
        _SHARED_SIGNAL_SERVICE = SignalService()
    return _SHARED_SIGNAL_SERVICE
