"""Phase 5 portfolio constraints for the tiered scanner.

Applied *after* risk-adjusted ranking and *before* the response slice so the scanner
never emits more concurrent directional exposure than the configured limits allow.
WAIT rows are observational and always pass through.

Three limits apply to directional rows, in this order:
1. concurrent directional signals,
2. cumulative capital at risk,
3. per-sector count,
4. return correlation against already-accepted signals (when close series are supplied).

The correlation guard is a real |Pearson r| of daily returns, not a sector proxy. It is
skipped when no close series are supplied, so callers that only have ranked rows keep the
previous behaviour.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.schemas.signal import SignalAction

_DIRECTIONAL = (SignalAction.BUY, SignalAction.SELL)


def _is_directional(item: Any) -> bool:
    action = getattr(item, "action", None)
    if action is None:
        return False
    return action in _DIRECTIONAL or str(action).upper() in ("BUY", "SELL")


def _return_series(closes: Any, lookback: int) -> Optional[pd.Series]:
    """Causal daily-return series for one symbol, or None when too short."""
    if closes is None:
        return None
    try:
        s = pd.Series(closes).astype(float).dropna()
    except Exception:
        return None
    if len(s) < 15:
        return None
    rets = s.pct_change().dropna().tail(max(10, int(lookback)))
    return rets if len(rets) >= 10 else None


def _max_abs_correlation(
    symbol: str,
    accepted_symbols: List[str],
    closes_by_symbol: Dict[str, Any],
    lookback: int,
) -> Dict[str, Any]:
    """Largest |corr| of the candidate's returns against every accepted signal."""
    cand = _return_series(closes_by_symbol.get(symbol), lookback)
    if cand is None or not accepted_symbols:
        return {"max_abs_correlation": 0.0, "correlated_with": None, "pairs": {}}

    pairs: Dict[str, float] = {}
    for other in accepted_symbols:
        if other == symbol:
            continue
        ser = _return_series(closes_by_symbol.get(other), lookback)
        if ser is None:
            continue
        joined = pd.concat([cand, ser], axis=1, join="inner").dropna()
        if len(joined) < 10:
            continue
        a, b = joined.iloc[:, 0], joined.iloc[:, 1]
        if float(a.std()) == 0.0 or float(b.std()) == 0.0:
            continue
        corr = float(a.corr(b))
        if np.isfinite(corr):
            pairs[other] = round(corr, 3)

    if not pairs:
        return {"max_abs_correlation": 0.0, "correlated_with": None, "pairs": {}}
    top = max(pairs, key=lambda k: abs(pairs[k]))
    return {
        "max_abs_correlation": round(abs(pairs[top]), 3),
        "correlated_with": top,
        "pairs": pairs,
    }


def apply_portfolio_constraints(
    items: List[Any],
    *,
    max_concurrent: Optional[int] = None,
    max_per_sector: Optional[int] = None,
    max_capital_at_risk_pct: Optional[float] = None,
    risk_per_trade_pct: Optional[float] = None,
    closes_by_symbol: Optional[Dict[str, Any]] = None,
    max_correlation: Optional[float] = None,
    correlation_lookback_bars: Optional[int] = None,
) -> List[Any]:
    """Filter ranked items down to the portfolio limits, preserving rank order.

    Capital-at-risk accounting: every accepted directional signal risks
    ``risk_per_trade_pct`` of capital (the live risk gate's per-trade budget), so the
    cumulative open risk can never exceed ``max_capital_at_risk_pct``.

    Correlation accounting: when ``closes_by_symbol`` is given, a candidate whose daily
    returns correlate above ``max_correlation`` with an already-accepted signal is
    dropped. This stops the scanner from publishing five names that are one trade.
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
    max_corr = float(
        max_correlation if max_correlation is not None else settings.PORTFOLIO_MAX_CORRELATION
    )
    lookback = int(
        correlation_lookback_bars
        if correlation_lookback_bars is not None
        else settings.PORTFOLIO_CORRELATION_LOOKBACK_BARS
    )
    use_correlation = bool(closes_by_symbol) and max_corr > 0.0

    accepted: List[Any] = []
    accepted_symbols: List[str] = []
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
        symbol = str(getattr(item, "symbol", "") or "").upper()
        if use_correlation and symbol and accepted_symbols:
            corr = _max_abs_correlation(symbol, accepted_symbols, closes_by_symbol or {}, lookback)
            if float(corr["max_abs_correlation"]) > max_corr:
                continue
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        directional_count += 1
        capital_at_risk += risk_pct
        if symbol:
            accepted_symbols.append(symbol)
        accepted.append(item)

    return accepted
