"""Extensible Strategy Registry across Scalping, Intraday, Short-Term, Swing & Combination Modules."""

from typing import Dict, List, Optional

from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup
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
        """Return grouped catalog of all 52 strategies by horizon."""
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

    def evaluate_all(
        self,
        ctx: StrategyContext,
        horizon: Optional[str] = None,
    ) -> Dict[str, List[StrategySetup]]:
        """Run matching strategies and strictly segregate confirmed vs unconfirmed setups."""
        confirmed: List[StrategySetup] = []
        unconfirmed: List[StrategySetup] = []

        for strat in self._strategies:
            if horizon is not None and strat.horizon not in (horizon, "general"):
                continue
            setup = strat.evaluate(ctx)
            if setup is None:
                continue
            if setup.risk_reward_ratio == 0.0 and setup.entry_price > 0 and setup.stop_loss_reference > 0 and setup.target_reference > 0:
                exp_ret, rr, sl_dist = BaseStrategy._risk_metrics(
                    setup.entry_price, setup.stop_loss_reference, setup.target_reference
                )
                setup.expected_return_pct = exp_ret
                setup.risk_reward_ratio = rr
                setup.stop_loss_distance_pct = sl_dist
            if setup.confirmed:
                confirmed.append(setup)
            else:
                unconfirmed.append(setup)

        confirmed.sort(key=lambda s: s.confidence_score, reverse=True)
        unconfirmed.sort(key=lambda s: s.confidence_score, reverse=True)

        return {
            "confirmed": confirmed,
            "unconfirmed": unconfirmed,
        }
