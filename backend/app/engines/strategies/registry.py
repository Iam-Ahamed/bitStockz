"""Extensible Strategy Registry across Scalping, Intraday, Short-Term, Swing & Combination Modules."""

from typing import Dict, List, Optional

import pandas as pd

from app.core.config import get_settings
from app.engines.ml.meta_labeling import build_candidate_series
from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup, assess_historical_edge
from app.engines.strategies.combinations import (
    AdxEma50HtfStructureStrategy,
    AnchoredVwapVpObStrategy,
    AtrDonchianRsStrategy,
    BollingerSqueezeMacdStrategy,
    Ema20PullbackFvgEngulfingStrategy,
    EmaVwapRsiStrategy,
    OrbVwapRelVolStrategy,
    RsiObvDivergenceSupportStrategy,
    SupertrendAdxVolumeStrategy,
    VwapReclaimSweepChochStrategy,
)
from app.engines.strategies.intraday import INTRADAY_STRATEGIES
from app.engines.strategies.scalping import SCALPING_STRATEGIES
from app.engines.strategies.short_term import SHORT_TERM_STRATEGIES
from app.engines.strategies.swing import SWING_STRATEGIES

COMBINATION_STRATEGIES: List[BaseStrategy] = [
    EmaVwapRsiStrategy(),
    SupertrendAdxVolumeStrategy(),
    BollingerSqueezeMacdStrategy(),
    VwapReclaimSweepChochStrategy(),
    RsiObvDivergenceSupportStrategy(),
    AnchoredVwapVpObStrategy(),
    AtrDonchianRsStrategy(),
    Ema20PullbackFvgEngulfingStrategy(),
    OrbVwapRelVolStrategy(),
    AdxEma50HtfStructureStrategy(),
]


class StrategyRegistry:
    """Evaluates registered strategies globally or scoped by trading horizon."""

    def __init__(self, strategies: Optional[List[BaseStrategy]] = None) -> None:
        if strategies is not None:
            self._strategies = list(strategies)
        else:
            self._strategies = (
                COMBINATION_STRATEGIES
                + SCALPING_STRATEGIES
                + INTRADAY_STRATEGIES
                + SHORT_TERM_STRATEGIES
                + SWING_STRATEGIES
            )

    def register(self, strategy: BaseStrategy) -> None:
        """Add a new strategy module without modifying existing application code."""
        self._strategies.append(strategy)

    def list_strategy_names(self, horizon: Optional[str] = None) -> List[str]:
        if horizon is None:
            return [s.strategy_name for s in self._strategies]
        return [s.strategy_name for s in self._strategies if s.horizon == horizon]

    def list_strategies(self, horizon: Optional[str] = None) -> List[BaseStrategy]:
        if horizon is None:
            return list(self._strategies)
        return [s for s in self._strategies if s.horizon == horizon]

    def get_catalog(self) -> Dict[str, List[Dict[str, str]]]:
        """Return grouped catalog of all registered strategies by horizon."""
        grouped: Dict[str, List[Dict[str, str]]] = {
            "scalping": [],
            "intraday": [],
            "short_term": [],
            "swing": [],
            "general": [],
        }
        for s in self._strategies:
            bucket = grouped.setdefault(s.horizon, [])
            bucket.append({"strategy_name": s.strategy_name, "holding_period": s.holding_period})
        return grouped

    def candidate_series(
        self,
        ctx: StrategyContext,
        horizon: Optional[str] = None,
    ) -> pd.Series:
        """Per-bar candidate direction (``+1`` bullish, ``-1`` bearish, ``0`` no candidate).

        This is the candidate set the meta-labeler is trained on: the deterministic rule
        layer proposes a trade, the ML layer then judges whether that specific trade
        reaches its target before its stop.  Bars where the rules disagree are dropped.
        """
        strategies = [
            s for s in self._strategies if horizon is None or s.horizon in (horizon, "general")
        ]
        if not strategies:
            return pd.Series(dtype=int)
        return build_candidate_series(strategies, ctx)

    def evaluate_all(
        self,
        ctx: StrategyContext,
        horizon: Optional[str] = None,
    ) -> Dict[str, List[StrategySetup]]:
        """Run matching strategies and strictly segregate confirmed vs unconfirmed setups."""
        confirmed: List[StrategySetup] = []
        unconfirmed: List[StrategySetup] = []
        ideas: List[StrategySetup] = []

        settings = get_settings()
        min_atr_mult = float(settings.MIN_STOP_ATR_MULT)
        max_stop_pct = float(settings.MAX_STOP_RISK_PCT)
        atr_val = float(ctx.technical.get("atr_14", 0.0))

        for strat in self._strategies:
            if horizon is not None and strat.horizon not in (horizon, "general"):
                continue
            setup = strat.evaluate(ctx)
            if setup is None:
                continue

            # Enforce >= MIN_STOP_ATR_MULT * ATR(14) stop floor and valid level geometry
            if setup.entry_price > 0 and atr_val > 0:
                min_stop_dist = min_atr_mult * max(atr_val, setup.entry_price * 0.004)
                cur_dist = abs(setup.entry_price - setup.stop_loss_reference)
                if cur_dist < min_stop_dist:
                    if setup.direction == "BULLISH":
                        setup.stop_loss_reference = round(setup.entry_price - min_stop_dist, 2)
                    else:
                        setup.stop_loss_reference = round(setup.entry_price + min_stop_dist, 2)
                setup.target_reference = round(
                    max(setup.target_reference, setup.entry_price + 1.5 * abs(setup.entry_price - setup.stop_loss_reference))
                    if setup.direction == "BULLISH"
                    else min(setup.target_reference, setup.entry_price - 1.5 * abs(setup.entry_price - setup.stop_loss_reference)),
                    2,
                )

            if setup.entry_price > 0 and setup.stop_loss_reference > 0 and setup.target_reference > 0:
                exp_ret, rr, sl_dist = BaseStrategy._risk_metrics(
                    setup.entry_price, setup.stop_loss_reference, setup.target_reference
                )
                setup.expected_return_pct = exp_ret
                setup.risk_reward_ratio = rr
                setup.stop_loss_distance_pct = sl_dist

            # Statistical edge gate: the confidence interval must not sit wholly below
            # breakeven; thin but otherwise viable samples remain visible as ideas.
            strategy_confirmed = setup.confirmed
            assessed_perf = assess_historical_edge(setup.historical_performance)
            setup.historical_performance = assessed_perf
            setup.confirmed = strategy_confirmed and bool(assessed_perf.get("statistically_valid"))
            idea_candidate = strategy_confirmed and bool(assessed_perf.get("idea_eligible"))
            if not setup.confirmed:
                setup.confirmed = False

            # Daily rolling 30-trade live monitor: auto-disable strategies with rolling PF < 1.0
            try:
                from app.services.decision_ledger import get_shared_decision_ledger

                disable_reason = get_shared_decision_ledger().is_strategy_disabled(strat.strategy_name)
                if disable_reason:
                    setup.confirmed = False
                    idea_candidate = False
                    assessed_perf["auto_disabled"] = True
                    assessed_perf.setdefault("edge_failures", []).append(f"Auto-disabled: {disable_reason}")
            except Exception:
                pass

            if setup.stop_loss_distance_pct > max_stop_pct:
                setup.confirmed = False
                idea_candidate = False
                assessed_perf["edge_failures"].append(
                    f"Stop distance {setup.stop_loss_distance_pct:.1f}% > max {max_stop_pct:.1f}%"
                )

            if setup.confirmed:
                confirmed.append(setup)
            else:
                unconfirmed.append(setup)
                if idea_candidate:
                    setup.historical_performance["idea_eligible"] = True
                    ideas.append(setup)

        confirmed.sort(key=lambda s: s.confidence_score, reverse=True)
        unconfirmed.sort(key=lambda s: s.confidence_score, reverse=True)
        ideas.sort(key=lambda s: s.confidence_score, reverse=True)

        return {
            "confirmed": confirmed,
            "unconfirmed": unconfirmed,
            "ideas": ideas,
        }
