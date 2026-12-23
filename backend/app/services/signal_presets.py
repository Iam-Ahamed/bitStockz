"""Shared signal presets, horizon metadata, freshness rules, and decision-tier helpers."""

from typing import Any, Dict, List, Optional

from app.engines.analysis.snapshot import get_horizon_profile
from app.schemas.signal import HorizonType, SignalAction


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


def assert_strategy_ownership(signal: Any, selected_strategy_name: str) -> None:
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
    is_unavailable = "UNAVAILABLE" in declared
    is_stale = bool(getattr(report, "is_stale", False) or meta.get("is_stale", False) or is_unavailable)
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
    "MINERVINI_TREND": {
        "horizon": HorizonType.SWING,
        "min_rr": 1.8,
        "minervini_only": True,
    },
    "CANSLIM_RS": {
        "horizon": HorizonType.SWING,
        "min_expected_return": 3.0,
        "min_rel_volume": 1.3,
        "minervini_only": True,
    },
    "CONSOLIDATION_BREAKOUT": {
        "horizon": HorizonType.SHORT_TERM,
        "min_rel_volume": 1.3,
        "min_rr": 1.8,
        "consolidation_only": True,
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
            "minervini_only": False,
            "consolidation_only": False,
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
        "minervini_only": bool(cfg.get("minervini_only", False)),
        "consolidation_only": bool(cfg.get("consolidation_only", False)),
    }
