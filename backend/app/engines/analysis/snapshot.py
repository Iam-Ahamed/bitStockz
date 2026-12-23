"""Canonical analysis snapshot: ONE owner of lookback, timeframes, resampling & features.

Both the screener path and the stock-detail path call :func:`build_analysis_snapshot`.
Identical inputs therefore cannot produce a different direction, score, MTF label or
trade levels, which is the root cause of the contradiction documented in ``AUDIT.md``
(screener used ``1y`` + one timeframe, detail used ``730d`` + seven timeframes).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.core.logging import get_logger
from app.engines.data_ingestion.event_guard import EventAndCorporateActionGuard
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.market_intelligence.intelligence import MarketIntelligenceEngine
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine

logger = get_logger(__name__)

# Full diagnostic panel shown in the detail page only. Never used for scoring.
DIAGNOSTIC_TIMEFRAMES: Tuple[str, ...] = ("1wk", "1d", "1h", "30m", "15m", "5m", "1m")

# Single source of truth: horizon -> primary timeframe, lookback, minimum bars & scoring TFs.
HORIZON_PROFILES: Dict[str, Dict[str, Any]] = {
    "scalping": {
        "timeframe": "5m",
        "period": "15d",
        "min_bars": 25,
        "scoring_timeframes": ("5m",),
        "resample_from": {},
    },
    "intraday": {
        "timeframe": "15m",
        "period": "30d",
        "min_bars": 25,
        "scoring_timeframes": ("15m",),
        "resample_from": {},
    },
    "short_term": {
        "timeframe": "1d",
        "period": "2y",
        "min_bars": 60,
        "scoring_timeframes": ("1d", "1wk"),
        "resample_from": {"1wk": "1d"},
    },
    "swing": {
        "timeframe": "1d",
        "period": "2y",
        "min_bars": 60,
        "scoring_timeframes": ("1d", "1wk"),
        "resample_from": {"1wk": "1d"},
    },
}

DEFAULT_PROFILE_KEY = "short_term"

_tech_engine = TechnicalAnalysisEngine()
_pa_engine = PriceActionEngine()
_smc_engine = SmartMoneyConceptsEngine()
_ict_engine = ICTStrategyEngine()
_intel_engine = MarketIntelligenceEngine()
_mtf_engine = MultiTimeframeEngine(_tech_engine)
_event_guard = EventAndCorporateActionGuard()


def get_horizon_profile(horizon: str) -> Dict[str, Any]:
    """Return the canonical profile for a horizon (falls back to short_term)."""
    key = (horizon or DEFAULT_PROFILE_KEY).strip().lower()
    return dict(HORIZON_PROFILES.get(key, HORIZON_PROFILES[DEFAULT_PROFILE_KEY]))


@dataclass
class AnalysisSnapshot:
    """Immutable-by-convention view of one (symbol, horizon) decision input set."""

    symbol: str
    exchange: str
    horizon: str
    timeframe: str
    period: str
    primary_df: pd.DataFrame
    enriched: pd.DataFrame
    technical: Dict[str, Any]
    price_action: Dict[str, Any]
    smc: Dict[str, Any]
    ict: Dict[str, Any]
    regime: str
    regime_info: Dict[str, Any]
    mtf_dfs: Dict[str, pd.DataFrame]
    mtf: Dict[str, Any]
    htf_bias: str
    sector_momentum_pct: float
    event_risk_flags: List[str]
    tick_size: float
    inst_meta: Any
    allow_signal_generation: bool
    is_stale: bool
    stale_reason: Optional[str]
    warnings: List[str] = field(default_factory=list)
    full_mtf: Dict[str, Any] = field(default_factory=dict)
    full_mtf_dfs: Dict[str, pd.DataFrame] = field(default_factory=dict)
    primary_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def bars(self) -> int:
        return int(len(self.primary_df))

    @property
    def mtf_items(self) -> List[Dict[str, Any]]:
        return list(self.mtf.get("items", []))

    @property
    def mtf_score(self) -> float:
        return float(self.mtf.get("mtf_score", 0.0))

    @property
    def alignment_quality(self) -> str:
        return str(self.mtf.get("alignment_quality", "NEUTRAL_CONSOLIDATION"))

    @property
    def avg_daily_turnover_inr(self) -> float:
        """One liquidity number shared by both paths (sizing, ranking, gates)."""
        df = self.primary_df
        if df is None or df.empty:
            return 0.0
        try:
            return float((df["close"].tail(20) * df["volume"].tail(20)).mean())
        except Exception:
            return 0.0

    @property
    def daily_df(self) -> Optional[pd.DataFrame]:
        return self.mtf_dfs.get("1d")

    @property
    def weekly_df(self) -> Optional[pd.DataFrame]:
        return self.mtf_dfs.get("1wk")


def _build_scoring_dfs(
    primary_tf: str,
    df: pd.DataFrame,
    profile: Dict[str, Any],
    resampler: Any,
) -> Dict[str, pd.DataFrame]:
    """Assemble exactly the timeframes used for scoring, resampling locally when needed."""
    out: Dict[str, pd.DataFrame] = {primary_tf: df}
    for target_tf, source_tf in (profile.get("resample_from") or {}).items():
        if target_tf in profile["scoring_timeframes"] and target_tf not in out:
            src = out.get(source_tf)
            if src is None or src.empty:
                continue
            try:
                resampled = resampler.resample(src, source_tf, target_tf)
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("resample_failed", symbol=str(df.columns), error=str(exc))
                continue
            if resampled is not None and not resampled.empty:
                out[target_tf] = resampled
    return {tf: frame for tf, frame in out.items() if tf in profile["scoring_timeframes"]}


def build_analysis_snapshot(
    data_engine: Any,
    symbol: str,
    horizon: str,
    exchange: str = "NSE",
    enforce_freshness: bool = False,
    include_diagnostics: bool = False,
    preloaded_report: Any = None,
    benchmark_df: Optional[pd.DataFrame] = None,
    sector_momentum_pct: float = 0.0,
    timeframe_override: Optional[str] = None,
    preloaded_enriched: Optional[pd.DataFrame] = None,
    preloaded_technical: Optional[Dict[str, Any]] = None,
    preloaded_regime_info: Optional[Dict[str, Any]] = None,
) -> AnalysisSnapshot:
    """Build the one canonical snapshot used by both the screener and the detail page.

    ``preloaded_report`` lets the screener reuse its batch fetch without changing any
    computed value; ``include_diagnostics`` adds the display-only 7-timeframe panel
    that must never influence scoring.
    """
    sym = (symbol or "").strip().upper()
    profile = get_horizon_profile(horizon)
    primary_tf = (timeframe_override or profile["timeframe"]).strip().lower()

    report = preloaded_report
    if report is None:
        report = data_engine.fetch_ohlcv(
            symbol=sym,
            timeframe=primary_tf,
            exchange=exchange,
            period=profile["period"],
            min_bars=profile["min_bars"],
            enforce_freshness=enforce_freshness,
        )
    if report is None or not getattr(report, "passed", False) or report.cleaned_df is None or report.cleaned_df.empty:
        reason = "; ".join(getattr(report, "warnings", []) or []) or "No validated market data"
        raise ValueError(f"Unable to analyze {sym}: {reason}")

    primary_meta = dict(
        getattr(report, "fetch_meta", None)
        or getattr(data_engine, "last_fetch_meta", None)
        or {}
    )
    df = report.cleaned_df
    inst_meta = data_engine.get_instrument_meta(sym, exchange)

    enriched = (
        preloaded_enriched
        if preloaded_enriched is not None
        and len(preloaded_enriched) == len(df)
        and preloaded_enriched.index.equals(df.index)
        else _tech_engine.compute_dataframe(df, benchmark_df=benchmark_df)
    )
    technical = preloaded_technical if preloaded_technical is not None else _tech_engine.summarize(enriched)
    price_action = _pa_engine.analyze(enriched)
    smc = _smc_engine.analyze(enriched)
    ict = _ict_engine.analyze(enriched)

    if preloaded_regime_info is not None:
        regime_info = preloaded_regime_info
    else:
        regime_source = benchmark_df if benchmark_df is not None and not benchmark_df.empty else df
        regime_info = _intel_engine.classify_regime(_tech_engine.compute_dataframe(regime_source))
    regime = str(regime_info.get("regime", "SIDEWAYS_MARKET"))

    if timeframe_override and primary_tf != profile["timeframe"]:
        # Non-canonical timeframe: score on that single timeframe only, so it can never
        # be silently compared against the canonical profile's multi-timeframe score.
        scoring_dfs = {primary_tf: df}
    else:
        scoring_dfs = _build_scoring_dfs(
            primary_tf, df, profile, getattr(data_engine, "resampler", None)
        ) or {primary_tf: df}

    mtf = _mtf_engine.evaluate(
        scoring_dfs,
        horizon=horizon,
        precomputed_enriched={primary_tf: enriched},
        precomputed_summaries={primary_tf: technical},
        precomputed_pa={primary_tf: price_action},
        benchmark_df=benchmark_df,
    )
    mtf_items = list(mtf.get("items", []))
    htf_bias = str(mtf_items[-1]["bias"]) if mtf_items else "NEUTRAL"

    full_mtf: Dict[str, Any] = {}
    full_mtf_dfs: Dict[str, pd.DataFrame] = dict(scoring_dfs)
    if include_diagnostics:
        for diag_tf in DIAGNOSTIC_TIMEFRAMES:
            if diag_tf in full_mtf_dfs:
                continue
            try:
                rep = data_engine.fetch_ohlcv(
                    symbol=sym, timeframe=diag_tf, exchange=exchange, min_bars=20, update_meta=False
                )
            except TypeError:
                rep = data_engine.fetch_ohlcv(symbol=sym, timeframe=diag_tf, exchange=exchange, min_bars=20)
            if getattr(rep, "passed", False) and rep.cleaned_df is not None and not rep.cleaned_df.empty:
                full_mtf_dfs[diag_tf] = rep.cleaned_df
        full_mtf = _mtf_engine.evaluate(
            full_mtf_dfs,
            horizon=horizon,
            precomputed_enriched={primary_tf: enriched},
            precomputed_summaries={primary_tf: technical},
            precomputed_pa={primary_tf: price_action},
            benchmark_df=benchmark_df,
        )

    event_flags: List[str] = []
    if getattr(inst_meta, "fno_ban_active", False):
        event_flags.append("NSE_FNO_BAN")
    surveillance_tier = getattr(inst_meta, "surveillance_tier", "NONE")
    if surveillance_tier and surveillance_tier != "NONE":
        event_flags.append(str(surveillance_tier))
    guard_res = _event_guard.evaluate(symbol=sym, df=df)
    event_flags.extend(guard_res.get("event_risk_flags", []))
    event_flags = list(dict.fromkeys(event_flags))

    rep_freshness = str(
        getattr(report, "freshness_status", "") or (primary_meta or {}).get("freshness_status", "") or ""
    ).upper()
    rep_unavailable = "UNAVAILABLE" in rep_freshness
    rep_is_stale = bool(getattr(report, "is_stale", False) or rep_unavailable)
    rep_allow_gen = bool(getattr(report, "allow_signal_generation", True)) and not rep_unavailable and not rep_is_stale
    rep_stale_reason = getattr(report, "stale_reason", None) or (
        "Market data freshness is UNAVAILABLE." if rep_unavailable else None
    )

    return AnalysisSnapshot(
        symbol=sym,
        exchange=(exchange or "NSE").upper(),
        horizon=horizon,
        timeframe=primary_tf,
        period=str(profile["period"]),
        primary_df=df,
        enriched=enriched,
        technical=technical,
        price_action=price_action,
        smc=smc,
        ict=ict,
        regime=regime,
        regime_info=regime_info,
        mtf_dfs=scoring_dfs,
        mtf=mtf,
        htf_bias=htf_bias,
        sector_momentum_pct=float(sector_momentum_pct or 0.0),
        event_risk_flags=event_flags,
        tick_size=float(getattr(inst_meta, "tick_size", 0.05) or 0.05),
        inst_meta=inst_meta,
        allow_signal_generation=rep_allow_gen,
        is_stale=rep_is_stale,
        stale_reason=rep_stale_reason,
        warnings=list(getattr(report, "warnings", []) or []),
        full_mtf=full_mtf,
        full_mtf_dfs=full_mtf_dfs,
        primary_meta=primary_meta,
    )
