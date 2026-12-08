"""Phase 5 portfolio constraints for the tiered scanner.

Applied *after* risk-adjusted ranking and *before* the response slice so the scanner
never emits more concurrent directional exposure than the configured limits allow.
WAIT rows are observational and always pass through.
"""

from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.schemas.signal import SignalAction

_DIRECTIONAL = (SignalAction.BUY, SignalAction.SELL)


def _is_directional(item: Any) -> bool:
    action = getattr(item, "action", None)
    if action is None:
        return False
    return action in _DIRECTIONAL or str(action).upper() in ("BUY", "SELL")


def apply_portfolio_constraints(
    items: List[Any],
    *,
    max_concurrent: Optional[int] = None,
    max_per_sector: Optional[int] = None,
    max_capital_at_risk_pct: Optional[float] = None,
    risk_per_trade_pct: Optional[float] = None,
) -> List[Any]:
    """Filter ranked items down to the portfolio limits, preserving rank order.

    Capital-at-risk accounting: every accepted directional signal risks
    ``risk_per_trade_pct`` of capital (the live risk gate's per-trade budget), so the
    cumulative open risk can never exceed ``max_capital_at_risk_pct``.
    """
    settings = get_settings()
    max_concurrent = int(max_concurrent if max_concurrent is not None else settings.PORTFOLIO_MAX_CONCURRENT_SIGNALS)
    max_per_sector = int(max_per_sector if max_per_sector is not None else settings.PORTFOLIO_MAX_PER_SECTOR)
    max_car = float(
        max_capital_at_risk_pct
        if max_capital_at_risk_pct is not None
        else settings.PORTFOLIO_MAX_CAPITAL_AT_RISK_PCT
    )
    risk_pct = float(
        risk_per_trade_pct if risk_per_trade_pct is not None else settings.MAX_RISK_PER_TRADE_PCT
    )

    accepted: List[Any] = []
    sector_counts: Dict[str, int] = {}
    directional_count = 0
    capital_at_risk = 0.0

    for item in items:
        if not _is_directional(item):
            accepted.append(item)
            continue
        if directional_count >= max_concurrent:
            continue
        if capital_at_risk + risk_pct > max_car + 1e-9:
            continue
        sector = str(getattr(item, "sector", "") or "UNKNOWN")
        if sector_counts.get(sector, 0) >= max_per_sector:
            continue
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        directional_count += 1
        capital_at_risk += risk_pct
        accepted.append(item)

    return accepted
