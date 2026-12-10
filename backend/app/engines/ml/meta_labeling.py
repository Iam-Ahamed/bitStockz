"""Meta-labeling: rule-based strategies propose candidates, ML scores P(target before stop).

Why this module exists
----------------------
The production ensemble used to predict the *raw direction* of the next N bars on **every**
bar of history.  That is a different question from the one the platform actually asks when it
is about to publish a trade:

    "Given that a rule-based strategy just fired here, what is the probability that this
     specific trade reaches its target before its stop?"

Meta-labeling answers exactly that.  The candidate set is produced by the strategy layer
(deterministic rules), the label is produced by a triple barrier that is *identical to the
real risk plan* (same ATR stop multiple, same target formula, same time barrier), and the
model is trained **only on candidate bars**.

Every function here is strictly causal: a bar at index ``i`` may only use information from
bars ``<= i`` for its features, and its label may only use bars ``> i`` (the future), which is
the definition of a label rather than a feature.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.risk.manager import RiskManagementEngine

# Candidate directions
BULLISH = 1
BEARISH = -1
NO_CANDIDATE = 0


@dataclass(frozen=True)
class BarrierGeometry:
    """The risk geometry a candidate trade is judged against.

    Mirrors :class:`app.engines.risk.manager.RiskManagementEngine` exactly (same ATR stop
    multiple, same minimum R:R, same target floors) so the label describes the trade the
    platform would actually place, not an idealised one.
    """

    horizon: str
    stop_mult: float
    target_pct: float
    min_rr: float
    holding_bars: int


def horizon_barrier_geometry(horizon: str) -> BarrierGeometry:
    """Return the barrier geometry of a horizon, matching the live risk plan."""
    settings = get_settings()
    key = (horizon or "short_term").strip().lower()
    stop_mult = max(
        float(RiskManagementEngine.HORIZON_ATR_STOP_MULT.get(key, 1.8)),
        float(settings.MIN_STOP_ATR_MULT),
    )
    t1_pct, _t2_pct = RiskManagementEngine.HORIZON_TARGET_PCT.get(key, (0.022, 0.032))
    return BarrierGeometry(
        horizon=key,
        stop_mult=stop_mult,
        target_pct=float(t1_pct),
        min_rr=float(settings.MIN_RISK_REWARD_RATIO),
        holding_bars=int(
            {"scalping": 3, "intraday": 6, "short_term": 5, "swing": 15}.get(key, 5)
        ),
    )


def build_candidate_series(
    strategies: Iterable[object],
    ctx: object,
) -> pd.Series:
    """Majority-vote the candidate direction per bar across the supplied strategies.

    ``strategies`` are :class:`~app.engines.strategies.base.BaseStrategy` instances; each one
    exposes ``signal_series(ctx)`` returning ``+1`` (bullish), ``-1`` (bearish) or ``0``.
    Ties are dropped: a bar on which the rules disagree is not a candidate, because we cannot
    honestly say which side the meta-labeler is being asked about.

    The returned series is aligned to ``ctx.enriched_df.index``.
    """
    df = getattr(ctx, "enriched_df", None)
    if df is None or len(df) == 0:
        return pd.Series(dtype=int)

    votes = pd.DataFrame(index=df.index)
    for strat in strategies:
        try:
            series = strat.signal_series(ctx)  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - a broken strategy must not break the pipeline
            continue
        if series is None or len(series) == 0:
            continue
        aligned = pd.Series(series).reindex(df.index).fillna(0)
        votes[f"v_{getattr(strat, 'strategy_name', 'unknown')}"] = aligned.astype(float)

    if votes.empty:
        return pd.Series(0, index=df.index, dtype=int)

    # Two strategies that emit the same series are one piece of evidence, not two.  Counting
    # both would let a duplicated rule decide the majority vote on its own, so identical
    # columns are collapsed to the first one before voting.
    if votes.shape[1] > 1:
        kept: List[str] = []
        for col in votes.columns:
            values = votes[col].to_numpy()
            if any(np.array_equal(values, votes[other].to_numpy()) for other in kept):
                continue
            kept.append(str(col))
        votes = votes[kept]

    bull_votes = (votes > 0).sum(axis=1)
    bear_votes = (votes < 0).sum(axis=1)
    direction = pd.Series(0, index=df.index, dtype=int)
    direction[bull_votes > bear_votes] = BULLISH
    direction[bear_votes > bull_votes] = BEARISH
    return direction


def sample_uniqueness_weights(
    barrier_start_positions: Sequence[int],
    barrier_end_positions: Sequence[int],
) -> np.ndarray:
    """Return López de Prado's sample-uniqueness weight for each overlapping event.

    Overlapping triple-barrier labels share future price paths, so a naive training set
    over-counts the evidence: ten labels that all resolve on the same bar are really one
    observation.  The weight of event *i* is the average of ``1 / concurrency(t)`` over the
    bars its barrier window ``[start_i, end_i]`` spans, so a lone event keeps weight 1 and
    heavily overlapped events are discounted towards 0.

    ``barrier_start_positions`` / ``barrier_end_positions`` are the inclusive first and last
    bar of each event's barrier window (start <= end).
    """
    starts = [int(s) for s in barrier_start_positions]
    ends = [int(e) for e in barrier_end_positions]
    n = len(ends)
    if n == 0:
        return np.array([], dtype=float)
    if len(starts) != n:
        raise ValueError("barrier_start_positions and barrier_end_positions must have equal length")
    if n == 1:
        return np.array([1.0], dtype=float)

    max_end = max(ends)
    concurrency = np.zeros(max_end + 1, dtype=float)
    for s, e in zip(starts, ends):
        lo = max(0, s)
        hi = max(lo, e)
        concurrency[lo : hi + 1] += 1.0

    weights = np.zeros(n, dtype=float)
    for i, (s, e) in enumerate(zip(starts, ends)):
        lo = max(0, s)
        hi = max(lo, e)
        window = concurrency[lo : hi + 1]
        if window.size == 0:
            weights[i] = 1.0
            continue
        weights[i] = float(np.mean(1.0 / np.maximum(window, 1.0)))
    return weights


@dataclass
class MetaLabelDataset:
    """Candidate-only supervised dataset for the meta-labeler."""

    X: pd.DataFrame
    y_meta: pd.Series
    weights: pd.Series
    candidates: pd.Series
    barrier_end: pd.Series
    n_candidates: int
    n_long: int
    n_short: int
    positive_rate: float


def build_meta_label_dataset(
    enriched_df: pd.DataFrame,
    X: pd.DataFrame,
    candidates: pd.Series,
    geometry: BarrierGeometry,
) -> MetaLabelDataset:
    """Label every candidate bar with 'target hit before stop' inside the time barrier.

    ``X`` must already be the causal feature frame aligned to ``enriched_df.index``.  The
    returned ``y_meta`` is ``1.0`` when the target was touched before the stop within
    ``geometry.holding_bars`` bars, ``0.0`` otherwise (stop first, or time expiry) and
    ``NaN`` for bars that are not candidates.
    """
    if enriched_df is None or enriched_df.empty:
        empty = pd.Series(dtype=float)
        return MetaLabelDataset(X=X, y_meta=empty, weights=empty, candidates=empty, barrier_end=empty, n_candidates=0, n_long=0, n_short=0, positive_rate=0.0)

    index = enriched_df.index
    cand = candidates.reindex(index).fillna(0).astype(int) if candidates is not None else pd.Series(0, index=index, dtype=int)

    close = enriched_df["close"].to_numpy(dtype=float)
    high = enriched_df["high"].to_numpy(dtype=float)
    low = enriched_df["low"].to_numpy(dtype=float)
    atr = (
        enriched_df["atr_14"].to_numpy(dtype=float)
        if "atr_14" in enriched_df.columns
        else np.full(len(index), np.nan)
    )

    n = len(index)
    y = np.full(n, np.nan, dtype=float)
    barrier_end = np.full(n, -1, dtype=int)
    tp_price = np.full(n, np.nan, dtype=float)
    sl_price = np.full(n, np.nan, dtype=float)

    cand_vals = cand.to_numpy(dtype=int)
    holding = max(1, int(geometry.holding_bars))

    for i in range(n):
        direction = int(cand_vals[i])
        if direction == NO_CANDIDATE:
            continue
        entry = close[i]
        if not np.isfinite(entry) or entry <= 0:
            continue
        atr_safe = atr[i] if np.isfinite(atr[i]) else np.nan
        if not np.isfinite(atr_safe) or atr_safe <= 0:
            atr_safe = entry * 0.004
        atr_safe = max(atr_safe, entry * 0.004)
        risk = atr_safe * geometry.stop_mult
        if direction == BULLISH:
            sl = entry - risk
            tp = max(entry * (1.0 + geometry.target_pct), entry + geometry.min_rr * risk)
        else:
            sl = entry + risk
            tp = min(entry * (1.0 - geometry.target_pct), entry - geometry.min_rr * risk)
        tp_price[i] = tp
        sl_price[i] = sl

        label = 0.0
        end_i = min(n - 1, i + holding)
        for j in range(i + 1, min(n, i + holding + 1)):
            if direction == BULLISH:
                if low[j] <= sl:
                    label = 0.0
                    end_i = j
                    break
                if high[j] >= tp:
                    label = 1.0
                    end_i = j
                    break
            else:
                if high[j] >= sl:
                    label = 0.0
                    end_i = j
                    break
                if low[j] <= tp:
                    label = 1.0
                    end_i = j
                    break
        y[i] = label
        barrier_end[i] = end_i

    cand_mask = ~np.isnan(y)
    y_series = pd.Series(y, index=index)
    barrier_series = pd.Series(barrier_end, index=index)
    cand_series = pd.Series(cand_vals, index=index)

    # Sample-uniqueness weights over the candidate events only.
    cand_positions = np.where(cand_mask)[0]
    starts = [int(p) for p in cand_positions]
    ends = [int(barrier_end[p]) for p in cand_positions]
    w = sample_uniqueness_weights(starts, ends) if len(ends) else np.array([], dtype=float)
    weights = pd.Series(0.0, index=index)
    if len(cand_positions):
        weights.iloc[cand_positions] = w

    n_long = int(np.sum((cand_vals == BULLISH) & cand_mask))
    n_short = int(np.sum((cand_vals == BEARISH) & cand_mask))
    pos = float(np.nanmean(y)) if cand_mask.any() else 0.0

    return MetaLabelDataset(
        X=X,
        y_meta=y_series,
        weights=weights,
        candidates=cand_series,
        barrier_end=barrier_series,
        n_candidates=int(cand_mask.sum()),
        n_long=n_long,
        n_short=n_short,
        positive_rate=round(pos, 4),
    )
