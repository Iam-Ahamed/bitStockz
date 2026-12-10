"""Strict top-down arbitration chain.

Order is fixed: data quality -> regime -> HTF bias -> setup -> trigger -> risk gate ->
ML veto -> level ownership. The first failing stage blocks the candidate and the remaining
stages are recorded as skipped, so a lower layer can never upgrade a decision made above it.
Every stage emits exactly one ``reasons_pass``/``reasons_block`` line plus a trace entry.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.schemas.signal import SignalAction

STAGE_ORDER: tuple[str, ...] = (
    "DATA_QUALITY",
    "REGIME",
    "HTF_BIAS",
    "SETUP",
    "TRIGGER",
    "RISK_GATE",
    "ML_VETO",
    "META_LABEL",
    "LEVEL_SOURCE",
)

# Regimes in which no new directional risk may be taken.
BLOCKING_REGIMES: frozenset[str] = frozenset({"UNUSUAL_MARKET_CONDITIONS"})

# Entry types that represent an actual trigger rather than a pending watch level.
TRIGGER_ENTRY_TYPES: frozenset[str] = frozenset({"BREAKOUT", "PULLBACK"})


@dataclass
class ArbitrationContext:
    """All evidence for one (symbol, horizon) decision, already computed upstream."""

    symbol: str
    horizon: str
    regime: str
    htf_bias: str
    candidate_action: SignalAction
    signal: Any
    setup: Optional[Dict[str, Any]] = None
    technical: Dict[str, Any] = field(default_factory=dict)
    ml: Dict[str, Any] = field(default_factory=dict)
    is_stale: bool = False

    @property
    def direction(self) -> Optional[str]:
        if self.candidate_action == SignalAction.BUY:
            return "BULLISH"
        if self.candidate_action == SignalAction.SELL:
            return "BEARISH"
        return None


@dataclass
class ChainResult:
    action: SignalAction
    reasons_pass: List[str]
    reasons_block: List[str]
    stage_trace: List[Dict[str, Any]]
    blocked_at: Optional[str] = None
    level_source: Optional[str] = None


class ArbitrationChain:
    """Evaluates the fixed stage order and returns exactly one adjudicated action."""

    def evaluate(self, ctx: ArbitrationContext) -> ChainResult:
        settings = get_settings()
        direction = ctx.direction
        signal = ctx.signal
        plan = getattr(signal, "risk_plan", None)

        reasons_pass: List[str] = []
        reasons_block: List[str] = []
        trace: List[Dict[str, Any]] = []
        blocked_at: Optional[str] = None
        level_source: Optional[str] = None

        def record(stage: str, passed: bool, detail: str, *, skipped: bool = False) -> None:
            trace.append(
                {"stage": stage, "passed": bool(passed), "skipped": skipped, "detail": detail}
            )
            if skipped:
                return
            (reasons_pass if passed else reasons_block).append(f"{stage}: {detail}")

        if direction is None:
            # Candidate is already WAIT: nothing to adjudicate, keep the upstream explanation.
            for stage in STAGE_ORDER:
                record(stage, False, "Not evaluated: candidate is already WAIT.", skipped=True)
            blocked = list(getattr(signal, "blocking_reasons", []) or []) or [
                "No directional candidate to adjudicate."
            ]
            return ChainResult(
                action=SignalAction.WAIT,
                reasons_pass=[],
                reasons_block=blocked,
                stage_trace=trace,
                blocked_at="UPSTREAM_WAIT",
            )

        stage_results: List[tuple[str, bool, str]] = []

        # 1. Data quality: stale/invalid bars can never produce a directional signal.
        label = str(getattr(signal, "data_freshness_label", "LIVE") or "LIVE")
        data_ok = not ctx.is_stale and label != "STALE_BLOCKED"
        stage_results.append(
            (
                "DATA_QUALITY",
                data_ok,
                f"Freshness={label}; bars validated." if data_ok else f"Stale/invalid data (label={label}) — directional signals hard-blocked.",
            )
        )

        # 2. Regime: no new directional risk in hostile regimes.
        regime = str(ctx.regime or "UNKNOWN").upper()
        regime_ok = regime not in BLOCKING_REGIMES
        stage_results.append(
            (
                "REGIME",
                regime_ok,
                f"Regime {regime} permits directional risk." if regime_ok else f"Regime {regime} blocks new directional risk.",
            )
        )

        # 3. HTF bias: strict top-down agreement with the highest scoring timeframe.
        htf = str(ctx.htf_bias or "NEUTRAL").upper()
        htf_ok = htf == direction
        stage_results.append(
            (
                "HTF_BIAS",
                htf_ok,
                f"HTF bias {htf} agrees with {direction}." if htf_ok else f"HTF bias {htf} does not confirm {direction}.",
            )
        )

        # 4. Setup: a confirmed strategy pointing the same way.
        setup = ctx.setup or {}
        setup_dir = str(setup.get("direction", "")).upper()
        strat_name = str(setup.get("strategy_name") or "") or None
        setup_ok = bool(setup) and bool(setup.get("confirmed")) and setup_dir == direction
        if setup_ok:
            setup_detail = f"Confirmed {strat_name} ({setup_dir}, score {float(setup.get('selection_score') or 0.0):.1f})."
        elif not setup:
            setup_detail = "No strategy setup to anchor the trade."
        elif not setup.get("confirmed"):
            setup_detail = f"{strat_name} is an unconfirmed watch setup."
        else:
            setup_detail = f"{strat_name} is {setup_dir}, not {direction}."
        stage_results.append(("SETUP", setup_ok, setup_detail))

        # 5. Trigger: price actually reached an actionable entry, not a watch level.
        entry_type = str(getattr(signal, "entry_type", "") or "").upper()
        trigger_ok = entry_type in TRIGGER_ENTRY_TYPES
        stage_results.append(
            (
                "TRIGGER",
                trigger_ok,
                f"Entry trigger confirmed ({entry_type})." if trigger_ok else f"No confirmed trigger (entry_type={entry_type or 'NONE'}).",
            )
        )

        # 6. Risk gate: approval, complete levels and the minimum R:R.
        rr = getattr(plan, "risk_reward_ratio", None)
        approved = bool(getattr(plan, "approved", False))
        has_levels = bool(
            getattr(plan, "stop_loss", None)
            and getattr(plan, "target_1", None)
            and getattr(plan, "entry_price", None)
        )
        risk_ok = (
            approved
            and has_levels
            and rr is not None
            and float(rr) >= float(settings.MIN_RISK_REWARD_RATIO)
        )
        if risk_ok:
            risk_detail = f"Risk gate approved; R:R {float(rr):.2f} >= {float(settings.MIN_RISK_REWARD_RATIO):.2f}."
        elif not approved:
            risk_detail = str(getattr(plan, "rejection_reason", "") or "Risk gate not approved.")
        elif not has_levels:
            risk_detail = "Risk plan missing stop-loss, target or entry level."
        else:
            risk_detail = (
                f"R:R {float(rr or 0.0):.2f} < {float(settings.MIN_RISK_REWARD_RATIO):.2f} minimum."
                if rr is not None
                else "R:R not computed."
            )
        stage_results.append(("RISK_GATE", risk_ok, risk_detail))

        # 7. ML veto: a computed probability must beat the unconditional rate for that side.
        #    The hurdle is the label base rate (P(target before stop) on a random candidate),
        #    not a fixed 0.50. A calibrated model on a 28% base rate almost never prints above
        #    0.50, so a fixed threshold vetoed nearly every BUY while passing nearly every SELL.
        bull = ctx.ml.get("bullish_probability")
        base_rate = ctx.ml.get("positive_rate")
        base_p = float(base_rate) if base_rate is not None else None
        if bull is None:
            # A missing probability is missing evidence, not a bearish prediction.  The default
            # policy still blocks (no model corroboration), but says so explicitly so the trace
            # never reads as "the model rejected this signal".  "strict_rr" lets the signal
            # through only when the plan clears a higher R:R bar - a conservative control.
            policy = str(getattr(settings, "ML_MISSING_POLICY", "veto") or "veto").strip().lower()
            if policy == "strict_rr":
                buffer_mult = float(getattr(settings, "ML_MISSING_RR_BUFFER", 1.5) or 1.5)
                required_rr = float(settings.MIN_RISK_REWARD_RATIO) * buffer_mult
                have_rr = float(rr) if rr is not None else 0.0
                ml_ok = have_rr >= required_rr
                ml_detail = (
                    f"ML probability unavailable - non-ML evidence only; R:R {have_rr:.2f} "
                    f"{'meets' if ml_ok else 'is below'} the {required_rr:.2f} conservative hurdle."
                )
            else:
                ml_ok = False
                ml_detail = (
                    "ML probability unavailable - blocked by the conservative missing-prediction "
                    "policy (not a model bearish verdict)."
                )
        else:
            bull_p = float(bull)
            per_model = ctx.ml.get("per_model_metrics") or {}
            any_cal = bool(per_model) and any(bool(m.get("is_calibrated")) for m in per_model.values())
            if direction == "BULLISH":
                if base_p is not None:
                    required = base_p
                    hurdle = f"base rate {base_p:.1%}"
                else:
                    required = float(settings.MIN_ML_BULLISH_PROB_FOR_BUY) if any_cal else 0.50
                    hurdle = f"{required:.1%} required"
                ml_ok = bull_p >= required
                ml_detail = (
                    f"ML bullish {bull_p:.1%} >= {hurdle}."
                    if ml_ok
                    else f"ML veto: bullish {bull_p:.1%} < {hurdle} (bearish {1.0 - bull_p:.1%})."
                )
            else:
                bear_p = 1.0 - bull_p
                if base_p is not None:
                    required = 1.0 - base_p
                    hurdle = f"base rate {required:.1%}"
                else:
                    required = float(settings.MIN_ML_BEARISH_PROB_FOR_SELL) if any_cal else 0.50
                    hurdle = f"{required:.1%} required"
                ml_ok = bear_p >= required
                ml_detail = (
                    f"ML bearish {bear_p:.1%} >= {hurdle}."
                    if ml_ok
                    else f"ML veto: bearish {bear_p:.1%} < {hurdle} (bullish {bull_p:.1%})."
                )
        stage_results.append(("ML_VETO", ml_ok, ml_detail))

        # 8. Meta-label veto: P(target before stop | candidate) must clear its floor.
        #    The stage is skipped (never blocking) when the meta-labeler could not be
        #    validated, so a thin candidate set cannot silently veto every signal.
        meta_info = ctx.ml.get("meta_label") or {}
        meta_status = str(meta_info.get("status") or "unavailable")
        if not bool(settings.META_LABEL_ENABLED):
            meta_ok = True
            meta_detail = "Meta-label gate disabled by configuration."
        elif meta_status == "validated":
            meta_prob = (
                meta_info.get("bullish_probability")
                if direction == "BULLISH"
                else meta_info.get("bearish_probability")
            )
            min_meta = float(settings.MIN_META_LABEL_PROB)
            if meta_prob is None:
                meta_ok = False
                meta_detail = "Meta-labeler validated but returned no probability for this side."
            elif float(meta_prob) < min_meta:
                meta_ok = False
                meta_detail = (
                    f"Meta-label veto: P(target before stop) {float(meta_prob):.1%} < {min_meta:.1%} required."
                )
            else:
                meta_ok = True
                meta_detail = (
                    f"Meta-label P(target before stop) {float(meta_prob):.1%} >= {min_meta:.1%} required."
                )
        else:
            meta_ok = True
            meta_detail = f"Meta-label gate not applied (status={meta_status})."
        stage_results.append(("META_LABEL", meta_ok, meta_detail))

        # 9. Level ownership: one strategy owns entry/stop/target naming across every panel.
        names = {
            str(getattr(signal, "strategy_id", "") or ""),
            str(getattr(signal, "strategy_name", "") or ""),
            str(getattr(plan, "strategy_id", "") or ""),
            str(strat_name or ""),
        }
        names.discard("")
        levels_ok = has_levels and len(names) == 1
        if levels_ok:
            level_source = next(iter(names))
            levels_detail = (
                f"Entry {getattr(plan, 'entry_price')}, stop {getattr(plan, 'stop_loss')}, "
                f"target {getattr(plan, 'target_1')} all owned by {level_source}."
            )
        elif not has_levels:
            levels_detail = "Levels missing — no single strategy can own the trade."
        else:
            levels_detail = f"Level ownership conflict across {sorted(names)}."
        stage_results.append(("LEVEL_SOURCE", levels_ok, levels_detail))

        action = ctx.candidate_action
        for stage, passed, detail in stage_results:
            record(stage, passed, detail)
            if not passed:
                blocked_at = stage
                action = SignalAction.WAIT
                break

        if blocked_at is not None:
            evaluated = {s for s, _, _ in stage_results[: [s for s, _, _ in stage_results].index(blocked_at) + 1]}
            for stage in STAGE_ORDER:
                if stage not in evaluated:
                    record(stage, False, f"Not evaluated: blocked at {blocked_at}.", skipped=True)

        return ChainResult(
            action=action,
            reasons_pass=reasons_pass,
            reasons_block=reasons_block,
            stage_trace=trace,
            blocked_at=blocked_at,
            level_source=level_source,
        )
