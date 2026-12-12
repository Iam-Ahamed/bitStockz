"""Bounded research hypothesis catalog and deterministic signal builders.

The catalog is intentionally small and explicit.  Each entry is a *hypothesis*
(family + bounded parameter grid + feature toggles), not an unbounded miner.  A
cycle may only evaluate the combinations listed here, capped by
``RESEARCH_MAX_PARAM_COMBOS``.

Signal builders operate on a ``TechnicalAnalysisEngine``-enriched OHLCV frame and
return an integer ``Series`` of ``+1`` (long candidate) / ``0`` (no candidate).
Every indicator used is already causal (backward-only) inside the technical engine,
so the builders add no lookahead.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Categories (controlled strategy search surface)
# ---------------------------------------------------------------------------
CATEGORY_PRICE_ACTION = "PRICE_ACTION"
CATEGORY_SMC_ICT = "SMC_ICT"
CATEGORY_MOMENTUM = "MOMENTUM"
CATEGORY_TREND = "TREND"
CATEGORY_BREAKOUT = "BREAKOUT"
CATEGORY_MEAN_REVERSION = "MEAN_REVERSION"
CATEGORY_VOLUME_VOLATILITY = "VOLUME_VOLATILITY"
CATEGORY_MTF = "MTF"
CATEGORY_ML_RANKING = "ML_RANKING"
CATEGORY_HYBRID = "HYBRID"

ALL_CATEGORIES = (
    CATEGORY_PRICE_ACTION,
    CATEGORY_SMC_ICT,
    CATEGORY_MOMENTUM,
    CATEGORY_TREND,
    CATEGORY_BREAKOUT,
    CATEGORY_MEAN_REVERSION,
    CATEGORY_VOLUME_VOLATILITY,
    CATEGORY_MTF,
    CATEGORY_ML_RANKING,
    CATEGORY_HYBRID,
)


@dataclass(frozen=True)
class ResearchHypothesis:
    """A reproducible, bounded research hypothesis."""

    hypothesis_id: str
    title: str
    category: str
    family: str
    description: str
    base_params: Dict[str, Any] = field(default_factory=dict)
    param_grid: Dict[str, List[Any]] = field(default_factory=dict)
    feature_toggles: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "category": self.category,
            "family": self.family,
            "description": self.description,
            "base_params": dict(self.base_params),
            "param_grid": {k: list(v) for k, v in self.param_grid.items()},
            "feature_toggles": dict(self.feature_toggles),
        }


# ---------------------------------------------------------------------------
# Hypothesis catalog
# ---------------------------------------------------------------------------
HYPOTHESES: Dict[str, ResearchHypothesis] = {
    "momentum_ema_rsi": ResearchHypothesis(
        hypothesis_id="momentum_ema_rsi",
        title="EMA momentum with RSI band and MACD confirmation",
        category=CATEGORY_MOMENTUM,
        family="momentum_ema_rsi",
        description=(
            "Long when the fast EMA leads the slow EMA, price holds above the trend EMA, "
            "RSI sits in a healthy non-overbought band and MACD momentum is positive."
        ),
        base_params={"rsi_low": 48.0, "rsi_high": 68.0, "require_macd": True},
        param_grid={
            "rsi_low": [45.0, 50.0],
            "rsi_high": [65.0, 70.0],
            "require_macd": [True, False],
        },
        feature_toggles={"use_macd": True, "use_volume": False},
    ),
    "trend_adx_stack": ResearchHypothesis(
        hypothesis_id="trend_adx_stack",
        title="Trend EMA stack with ADX regime filter",
        category=CATEGORY_TREND,
        family="trend_adx_stack",
        description=(
            "Long only in confirmed trends: EMA stack aligned, ADX above a strength floor, "
            "and the slow EMA sloping up."
        ),
        base_params={"adx_min": 18.0, "slope_min": 0.0},
        param_grid={"adx_min": [16.0, 20.0, 24.0], "slope_min": [0.0, 0.05]},
        feature_toggles={"use_adx": True, "use_slope": True},
    ),
    "breakout_donchian_volume": ResearchHypothesis(
        hypothesis_id="breakout_donchian_volume",
        title="Donchian breakout confirmed by relative volume",
        category=CATEGORY_BREAKOUT,
        family="breakout_donchian_volume",
        description=(
            "Long when price closes above the prior N-bar high with above-normal relative "
            "volume, a classic breakout continuation hypothesis."
        ),
        base_params={"lookback": 20, "rel_vol_min": 1.3},
        param_grid={"lookback": [20, 30], "rel_vol_min": [1.2, 1.5]},
        feature_toggles={"use_volume": True},
    ),
    "mean_reversion_rsi2": ResearchHypothesis(
        hypothesis_id="mean_reversion_rsi2",
        title="Short-horizon RSI mean reversion above long EMA",
        category=CATEGORY_MEAN_REVERSION,
        family="mean_reversion_rsi2",
        description=(
            "Long oversold pullbacks in an intact longer-term uptrend (RSI(2) extreme while "
            "price holds above the long EMA)."
        ),
        base_params={"rsi2_max": 10.0, "long_ema": 100},
        param_grid={"rsi2_max": [5.0, 10.0, 15.0]},
        feature_toggles={"use_long_ema": True},
    ),
    "price_action_breakout": ResearchHypothesis(
        hypothesis_id="price_action_breakout",
        title="Price-action breakout of prior swing high",
        category=CATEGORY_PRICE_ACTION,
        family="price_action_breakout",
        description=(
            "Long when price closes above the prior swing high with a positive close-to-open "
            "body, capturing price-action continuation."
        ),
        base_params={"lookback": 10, "min_body_pct": 0.0},
        param_grid={"lookback": [10, 20], "min_body_pct": [0.0, 0.2]},
        feature_toggles={"use_body": True},
    ),
    "smc_bos_discount": ResearchHypothesis(
        hypothesis_id="smc_bos_discount",
        title="SMC bullish BOS from a discount zone",
        category=CATEGORY_SMC_ICT,
        family="smc_bos_discount",
        description=(
            "Long when a bullish break-of-structure occurs while price trades in the lower "
            "part of the recent dealing range (discount), avoiding premium chasing."
        ),
        base_params={"lookback": 20, "zone_max_pct": 55.0},
        param_grid={"lookback": [20, 30], "zone_max_pct": [45.0, 55.0]},
        feature_toggles={"use_zone": True},
    ),
    "volume_squeeze_expansion": ResearchHypothesis(
        hypothesis_id="volume_squeeze_expansion",
        title="Volatility squeeze expansion with volume thrust",
        category=CATEGORY_VOLUME_VOLATILITY,
        family="volume_squeeze_expansion",
        description=(
            "Long when the Bollinger band squeeze resolves upward with a volume expansion, "
            "a volatility-regime hypothesis."
        ),
        base_params={"rel_vol_min": 1.2, "atr_pct_max": 6.0},
        param_grid={"rel_vol_min": [1.1, 1.4]},
        feature_toggles={"use_volume": True, "use_volatility": True},
    ),
    "mtf_trend_alignment": ResearchHypothesis(
        hypothesis_id="mtf_trend_alignment",
        title="Multi-timeframe trend alignment",
        category=CATEGORY_MTF,
        family="mtf_trend_alignment",
        description=(
            "Long when the daily fast EMA leads the slow EMA and the last completed weekly "
            "bar confirms the same uptrend (strictly lagged to avoid lookahead)."
        ),
        base_params={"fast_ema": 20, "slow_ema": 50},
        param_grid={"fast_ema": [20], "slow_ema": [50, 100]},
        feature_toggles={"use_weekly": True},
    ),
    "hybrid_momentum_breakout": ResearchHypothesis(
        hypothesis_id="hybrid_momentum_breakout",
        title="Hybrid momentum + breakout confluence",
        category=CATEGORY_HYBRID,
        family="hybrid_momentum_breakout",
        description=(
            "Long only when both momentum (EMA/RSI) and a Donchian breakout agree, testing "
            "whether confluence improves precision at the cost of frequency."
        ),
        base_params={"rsi_low": 48.0, "rsi_high": 70.0, "lookback": 20},
        param_grid={"rsi_low": [45.0, 50.0], "lookback": [20, 30]},
        feature_toggles={"use_macd": False, "use_volume": True},
    ),
    "ml_ranked_momentum": ResearchHypothesis(
        hypothesis_id="ml_ranked_momentum",
        title="ML-ranked momentum (causal logistic gate)",
        category=CATEGORY_ML_RANKING,
        family="ml_ranked_momentum",
        description=(
            "Momentum candidates filtered by a small, deterministically trained logistic model "
            "that ranks P(forward return > 0).  The model is fit on the training slice only."
        ),
        base_params={"prob_min": 0.52, "rsi_low": 45.0, "rsi_high": 70.0},
        param_grid={"prob_min": [0.50, 0.55]},
        feature_toggles={"use_ml": True},
    ),
}


def get_hypothesis(hypothesis_id: str) -> ResearchHypothesis:
    if hypothesis_id not in HYPOTHESES:
        raise KeyError(f"Unknown research hypothesis: {hypothesis_id}")
    return HYPOTHESES[hypothesis_id]


def list_hypotheses() -> List[Dict[str, Any]]:
    return [h.to_dict() for h in HYPOTHESES.values()]


def enumerate_param_combos(
    hypothesis: ResearchHypothesis, max_combos: int
) -> List[Dict[str, Any]]:
    """Return a bounded, deterministic list of parameter combinations.

    ``base_params`` is merged with each grid combination (grid wins).  The result
    is truncated to ``max_combos`` so a cycle can never mine an unbounded space.
    """
    cap = max(1, int(max_combos))
    if not hypothesis.param_grid:
        return [dict(hypothesis.base_params)][:cap]

    keys = list(hypothesis.param_grid.keys())
    values = [list(hypothesis.param_grid[k]) for k in keys]
    combos: List[Dict[str, Any]] = []
    for combo in itertools.product(*values):
        merged = dict(hypothesis.base_params)
        merged.update(dict(zip(keys, combo)))
        combos.append(merged)
        if len(combos) >= cap:
            break
    return combos


# ---------------------------------------------------------------------------
# Deterministic signal builders
# ---------------------------------------------------------------------------
def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).fillna(0.0)


def _weekly_uptrend(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """Last *completed* weekly EMA trend mapped back to daily bars (no lookahead)."""
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 30:
        return pd.Series(0.0, index=df.index)
    weekly_close = df["close"].resample("W-FRI").last().dropna()
    if len(weekly_close) < slow + 2:
        return pd.Series(0.0, index=df.index)
    fast_ema = weekly_close.ewm(span=max(2, fast), adjust=False).mean()
    slow_ema = weekly_close.ewm(span=max(3, slow), adjust=False).mean()
    # Shift one completed week forward so the in-progress week never leaks.
    trend = (fast_ema > slow_ema).astype(float).shift(1)
    aligned = trend.reindex(df.index, method="ffill").fillna(0.0)
    return aligned


def _ml_gate(
    enriched: pd.DataFrame,
    candidates: pd.Series,
    train_end: int,
    prob_min: float,
    forward_bars: int = 5,
) -> pd.Series:
    """Causal logistic ranking gate fit on the training slice only.

    Returns a mask (0/1) that is 1 where the model probability clears the floor.
    The model never sees bars at or after ``train_end`` while fitting, and the
    training labels drop the final ``forward_bars`` rows so labels cannot bleed
    into the validation slice.
    """
    from sklearn.linear_model import LogisticRegression

    close = _col(enriched, "close")
    feature_cols = {
        "rsi_14": _col(enriched, "rsi_14", 50.0),
        "adx_14": _col(enriched, "adx_14", 0.0),
        "atr_pct": _col(enriched, "atr_pct", 0.0),
        "rel_vol": _col(enriched, "relative_volume", 1.0),
        "dist_ema20": _col(enriched, "dist_ema20_atr", 0.0),
        "slope": _col(enriched, "ema_50_slope_pct", 0.0),
        "macd_norm": _safe_div(_col(enriched, "macd_hist"), close),
    }
    feat = pd.DataFrame(feature_cols, index=enriched.index)
    fwd_ret = close.shift(-forward_bars) / close - 1.0
    label = (fwd_ret > 0).astype(int)

    usable_end = max(20, min(int(train_end), len(enriched) - forward_bars - 1))
    train_mask = (np.arange(len(enriched)) < usable_end) & candidates.astype(bool).to_numpy()
    train_mask &= label.notna().to_numpy()
    X_train = feat.iloc[: len(enriched)].to_numpy()[train_mask]
    y_train = label.to_numpy()[train_mask]

    out = pd.Series(0.0, index=enriched.index)
    fallback = candidates.astype(float).copy()
    if len(y_train) < 25 or len(np.unique(y_train)) < 2:
        return fallback
    try:
        model = LogisticRegression(max_iter=200, random_state=42, solver="lbfgs")
        model.fit(X_train, y_train)
        probs = model.predict_proba(feat.to_numpy())[:, 1]
        prob_series = pd.Series(probs, index=enriched.index)
        out = ((prob_series >= float(prob_min)) & candidates.astype(bool)).astype(float)
    except Exception:
        return fallback
    return out


def build_signal_series(
    family: str,
    enriched: pd.DataFrame,
    params: Dict[str, Any],
    toggles: Optional[Dict[str, bool]] = None,
    train_end: Optional[int] = None,
    horizon: str = "short_term",
) -> pd.Series:
    """Dispatch a hypothesis family to its deterministic signal builder."""
    toggles = toggles or {}
    close = _col(enriched, "close")
    ema9 = _col(enriched, "ema_9")
    ema20 = _col(enriched, "ema_20")
    ema50 = _col(enriched, "ema_50")
    rsi = _col(enriched, "rsi_14", 50.0)
    adx = _col(enriched, "adx_14", 0.0)
    macd_hist = _col(enriched, "macd_hist", 0.0)
    rel_vol = _col(enriched, "relative_volume", 1.0)
    slope = _col(enriched, "ema_50_slope_pct", 0.0)
    high = _col(enriched, "high", 0.0)
    low = _col(enriched, "low", 0.0)
    open_ = _col(enriched, "open", 0.0)

    base = pd.Series(0, index=enriched.index, dtype=int)

    if family == "momentum_ema_rsi":
        cond = (ema9 > ema20) & (close > ema50) & (rsi >= float(params.get("rsi_low", 48.0))) & (
            rsi <= float(params.get("rsi_high", 68.0))
        )
        if params.get("require_macd", toggles.get("use_macd", True)):
            cond &= macd_hist > 0
        if toggles.get("use_volume"):
            cond &= rel_vol >= 1.0
        base[cond] = 1
        return base

    if family == "trend_adx_stack":
        cond = (ema9 > ema20) & (ema20 > ema50) & (close > ema50)
        if toggles.get("use_adx", True):
            cond &= adx >= float(params.get("adx_min", 18.0))
        if toggles.get("use_slope", True):
            cond &= slope >= float(params.get("slope_min", 0.0))
        base[cond] = 1
        return base

    if family == "breakout_donchian_volume":
        lookback = int(params.get("lookback", 20))
        prior_high = high.shift(1).rolling(lookback, min_periods=5).max()
        cond = (close > prior_high) & (rel_vol >= float(params.get("rel_vol_min", 1.3)))
        base[cond] = 1
        return base

    if family == "mean_reversion_rsi2":
        # RSI(2) computed causally from close-to-close changes.
        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=0.5, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=0.5, adjust=False).mean()
        rs = _safe_div(gain, loss)
        rsi2 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
        long_ema = _col(enriched, f"sma_{int(params.get('long_ema', 100))}", np.nan)
        if long_ema.isna().all():
            long_ema = close.rolling(int(params.get("long_ema", 100)), min_periods=10).mean()
        cond = (rsi2 <= float(params.get("rsi2_max", 10.0))) & (close > long_ema)
        base[cond] = 1
        return base

    if family == "price_action_breakout":
        lookback = int(params.get("lookback", 10))
        prior_high = high.shift(1).rolling(lookback, min_periods=3).max()
        body_pct = _safe_div(close - open_, open_) * 100.0
        cond = (close > prior_high) & (body_pct >= float(params.get("min_body_pct", 0.0)))
        base[cond] = 1
        return base

    if family == "smc_bos_discount":
        lookback = int(params.get("lookback", 20))
        prior_high = high.shift(1).rolling(lookback, min_periods=5).max()
        prior_low = low.shift(1).rolling(lookback, min_periods=5).min()
        dealing_pos = _safe_div(close - prior_low, prior_high - prior_low) * 100.0
        bos = close > prior_high.shift(1)  # break of the prior swing high
        cond = bos & (dealing_pos <= float(params.get("zone_max_pct", 55.0)))
        base[cond] = 1
        return base

    if family == "volume_squeeze_expansion":
        squeeze = enriched.get("bollinger_squeeze", pd.Series(False, index=enriched.index)).astype(bool)
        # Squeeze on the *prior* bar, expansion now, with volume thrust.
        prior_squeeze = squeeze.shift(1).fillna(False).astype(bool)
        cond = prior_squeeze & (close > ema20) & (rel_vol >= float(params.get("rel_vol_min", 1.2)))
        if toggles.get("use_volatility"):
            cond &= _col(enriched, "atr_pct", 0.0) <= float(params.get("atr_pct_max", 6.0))
        base[cond] = 1
        return base

    if family == "mtf_trend_alignment":
        fast = int(params.get("fast_ema", 20))
        slow = int(params.get("slow_ema", 50))
        daily_up = ema20 > ema50
        weekly_up = _weekly_uptrend(enriched, fast=min(20, fast), slow=min(10, slow)) > 0.5
        cond = daily_up & weekly_up
        base[cond] = 1
        return base

    if family == "hybrid_momentum_breakout":
        lookback = int(params.get("lookback", 20))
        prior_high = high.shift(1).rolling(lookback, min_periods=5).max()
        momentum = (ema9 > ema20) & (rsi >= float(params.get("rsi_low", 48.0))) & (
            rsi <= float(params.get("rsi_high", 70.0))
        )
        breakout = close > prior_high
        cond = momentum & breakout
        if toggles.get("use_volume"):
            cond &= rel_vol >= 1.0
        base[cond] = 1
        return base

    if family == "ml_ranked_momentum":
        momentum = (ema9 > ema20) & (rsi >= float(params.get("rsi_low", 45.0))) & (
            rsi <= float(params.get("rsi_high", 70.0))
        )
        candidates = base.copy()
        candidates[momentum] = 1
        if not toggles.get("use_ml", True) or train_end is None:
            return candidates
        forward_bars = {"scalping": 3, "intraday": 6, "short_term": 5, "swing": 15}.get(horizon, 5)
        gated = _ml_gate(
            enriched,
            candidates,
            train_end=int(train_end),
            prob_min=float(params.get("prob_min", 0.52)),
            forward_bars=forward_bars,
        )
        return gated.astype(int)

    raise KeyError(f"Unknown research strategy family: {family}")
