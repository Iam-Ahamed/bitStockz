"""Stock Screening Engine with 16 Categories, Multi-Criteria Filters & Risk-Adjusted Ranking."""

from typing import List, Optional

from app.schemas.screener import ScreenerItem
from app.schemas.signal import SignalAction


class StockScreeningEngine:
    """Filters and ranks screened NSE/BSE opportunities across all user criteria."""

    def filter_and_rank(
        self,
        items: List[ScreenerItem],
        action_filter: Optional[SignalAction] = None,
        category_filter: Optional[str] = None,
        sector_filter: Optional[str] = None,
        market_cap_filter: Optional[str] = None,
        strategy_filter: Optional[str] = None,
        holding_period_filter: Optional[str] = None,
        regime_filter: Optional[str] = None,
        min_expected_return: Optional[float] = None,
        min_rr: Optional[float] = None,
        min_reliability: Optional[float] = None,
        min_rel_volume: Optional[float] = None,
        min_confidence: float = 0.0,
    ) -> List[ScreenerItem]:
        """Apply multi-dimensional user filters and sort by actionable risk-adjusted rank."""
        filtered: List[ScreenerItem] = []

        for item in items:
            if item.confidence_score < min_confidence:
                continue
            if action_filter is not None and item.action != action_filter:
                continue
            if category_filter and category_filter.upper() not in item.categories:
                continue
            if sector_filter and (item.sector or "").lower() != sector_filter.lower():
                continue
            if market_cap_filter and item.market_cap_tier.upper() != market_cap_filter.upper():
                continue
            if strategy_filter and strategy_filter.lower() not in (item.strategy_name or "").lower():
                continue
            if holding_period_filter and holding_period_filter.lower() not in item.expected_holding_period.lower():
                continue
            if regime_filter and regime_filter.upper() not in item.regime.upper():
                continue
            if min_expected_return is not None and (item.expected_return_pct or 0.0) < min_expected_return:
                continue
            if min_rr is not None and (item.risk_reward_ratio or 0.0) < min_rr:
                continue
            if min_reliability is not None and (item.prediction_reliability or 0.0) < min_reliability:
                continue
            if min_rel_volume is not None and (item.relative_volume or 0.0) < min_rel_volume:
                continue
            filtered.append(item)

        return sorted(
            filtered,
            key=lambda x: (
                0 if x.action == SignalAction.WAIT else 1,
                x.near_miss_score,
                x.ranking_score,
                x.confidence_score,
            ),
            reverse=True,
        )

    def rank_opportunities(
        self,
        items: List[ScreenerItem],
        action_filter: Optional[SignalAction] = None,
        min_confidence: float = 0.0,
    ) -> List[ScreenerItem]:
        """Backward-compatible wrapper around filter_and_rank."""
        return self.filter_and_rank(
            items=items,
            action_filter=action_filter,
            min_confidence=min_confidence,
        )
