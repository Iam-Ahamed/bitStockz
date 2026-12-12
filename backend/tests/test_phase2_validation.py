"""Phase-2 regression tests: the two verified correctness defects of the arbiter/ML path.

1. A missing ML probability was reported as an ML *veto*.  The evidence was absent, not
   bearish, so the trace misled every reader (and removed fold 1 from the delivered book).
   The chain now has an explicit missing-prediction policy: ``veto`` (default, behaviour
   preserved) or ``strict_rr`` (pass only above a higher R:R hurdle).
2. ``build_candidate_series`` counted two byte-identical strategies as two votes, so one
   duplicated rule could decide the majority vote on its own.

The third defect, fabricated context features, is a data-quality limitation that is not
fixed here (it would change model inputs).  It is pinned by a characterization test so the
roadmap item cannot silently change shape.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (BACKEND_ROOT, BACKEND_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.engines.arbitration import ArbitrationChain, ArbitrationContext
from app.engines.arbitration import chain as chain_mod
from app.engines.ml.features import FeatureEngineer
from app.engines.ml.meta_labeling import build_candidate_series
from app.engines.ml.models_tabular import TabularModelSuite, purged_embargoed_splits
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)


def _settings(policy: str, buffer: float = 1.5) -> SimpleNamespace:
    return SimpleNamespace(
        MIN_RISK_REWARD_RATIO=1.5,
        META_LABEL_ENABLED=True,
        MIN_META_LABEL_PROB=0.5,
        ML_MISSING_POLICY=policy,
        ML_MISSING_RR_BUFFER=buffer,
        MIN_ML_BULLISH_PROB_FOR_BUY=0.55,
        MIN_ML_BEARISH_PROB_FOR_SELL=0.55,
    )


def _plan(rr: float = 2.0) -> RiskPlanOut:
    return RiskPlanOut(
        approved=True,
        rejection_reason=None,
        entry_price=2349.50,
        stop_loss=2289.41,
        target_1=2439.63,
        target_2=2500.0,
        risk_reward_ratio=rr,
        strategy_id="STRAT_A",
    )


def _signal(rr: float = 2.0) -> SignalOut:
    return SignalOut(
        symbol="DOMS",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        strategy_id="STRAT_A",
        strategy_name="STRAT_A",
        entry_type="BREAKOUT",
        confidence_score=78.0,
        composite_score=61.0,
        regime="STRONG_BULLISH_TREND",
        risk_plan=_plan(rr),
        rationale=["Synthetic fixture."],
        component_scores={"technical": 50.0, "ml": 10.0},
        shap_drivers={},
        is_stale=False,
        data_freshness_label="LIVE",
        generated_at=NOW,
    )


def _ctx(signal: SignalOut, ml: dict) -> ArbitrationContext:
    return ArbitrationContext(
        symbol="DOMS",
        horizon="short_term",
        regime="STRONG_BULLISH_TREND",
        htf_bias="BULLISH",
        candidate_action=signal.action,
        signal=signal,
        setup={"strategy_name": "STRAT_A", "direction": "BULLISH", "confirmed": True, "selection_score": 74.5},
        technical={"close": 2349.50},
        ml=ml,
        is_stale=False,
    )


# ------------------------------------------------------- missing ML probability policy


def test_missing_ml_probability_is_reported_as_unavailable_not_as_a_bearish_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chain_mod, "get_settings", lambda: _settings("veto"))
    res = ArbitrationChain().evaluate(_ctx(_signal(), ml={}))
    assert (res.action, res.blocked_at) == (SignalAction.WAIT, "ML_VETO")
    blocked = next(r for r in res.reasons_block if r.startswith("ML_VETO"))
    assert "unavailable" in blocked.lower()
    assert "bearish verdict" in blocked.lower()
    assert "veto cannot be cleared" not in blocked


def test_strict_rr_policy_lets_a_high_rr_signal_through_when_ml_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chain_mod, "get_settings", lambda: _settings("strict_rr", buffer=1.5))
    # 1.5 x the 1.5 minimum = 2.25 hurdle; R:R 3.0 clears it.
    res = ArbitrationChain().evaluate(_ctx(_signal(rr=3.0), ml={}))
    assert res.blocked_at is None
    assert res.action == SignalAction.BUY
    detail = next(r for r in res.reasons_pass if r.startswith("ML_VETO"))
    assert "unavailable" in detail.lower()

    # R:R 2.0 does not clear the 2.25 conservative hurdle, so the signal is still blocked.
    weak = ArbitrationChain().evaluate(_ctx(_signal(rr=2.0), ml={}))
    assert (weak.action, weak.blocked_at) == (SignalAction.WAIT, "ML_VETO")


def test_present_ml_probability_still_uses_the_base_rate_hurdle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chain_mod, "get_settings", lambda: _settings("strict_rr"))
    res = ArbitrationChain().evaluate(_ctx(_signal(), ml={"bullish_probability": 0.62, "positive_rate": 0.28}))
    assert res.blocked_at is None
    low = ArbitrationChain().evaluate(_ctx(_signal(), ml={"bullish_probability": 0.20, "positive_rate": 0.28}))
    assert (low.action, low.blocked_at) == (SignalAction.WAIT, "ML_VETO")


# ------------------------------------------------------------ duplicate strategy voting


def _enriched_frame(rows: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1000.0 + np.cumsum(rng.normal(0, 4.0, rows))
    high = close + rng.uniform(1.0, 6.0, rows)
    low = close - rng.uniform(1.0, 6.0, rows)
    df = pd.DataFrame(
        {
            "open": np.r_[close[0], close[:-1]],
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(100_000, 900_000, rows).astype(float),
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="B"),
    )
    return TechnicalAnalysisEngine().compute_dataframe(df)


class _Bull:
    strategy_name = "BULL"

    def signal_series(self, ctx):
        return pd.Series(1, index=ctx.enriched_df.index)


class _Bear:
    strategy_name = "BEAR"

    def signal_series(self, ctx):
        return pd.Series(-1, index=ctx.enriched_df.index)


class _BullClone:
    """Same series as ``_Bull`` under a different name - one rule implemented twice."""

    strategy_name = "BULL_CLONE"

    def signal_series(self, ctx):
        return pd.Series(1, index=ctx.enriched_df.index)


def test_identical_strategies_do_not_count_as_two_votes() -> None:
    ctx = SimpleNamespace(enriched_df=_enriched_frame())
    # Two identical bullish rules against one bearish rule is a 1-1 tie, not a bull win.
    assert (build_candidate_series([_Bull(), _BullClone(), _Bear()], ctx) == 0).all()
    # A real 2-1 majority still wins: the second bear differs on one bar only, so it is
    # genuinely separate evidence and keeps its vote.
    class _BearTail(_Bear):
        strategy_name = "BEAR_TAIL"

        def signal_series(self, c):
            s = pd.Series(-1, index=c.enriched_df.index)
            s.iloc[0] = 0
            return s

    series = build_candidate_series([_Bull(), _Bear(), _BearTail()], ctx)
    assert series.iloc[0] == 0
    assert (series.iloc[1:] == -1).all()


def test_distinct_strategies_keep_their_votes() -> None:
    ctx = SimpleNamespace(enriched_df=_enriched_frame())

    class _Mixed:
        strategy_name = "MIXED"

        def signal_series(self, c):
            s = pd.Series(0, index=c.enriched_df.index)
            s.iloc[10:] = 1
            return s

    # BULL fires everywhere; MIXED fires on the tail only.  Both are evidence, so the tail
    # keeps a bullish majority instead of collapsing to a tie.
    series = build_candidate_series([_Bull(), _Mixed(), _Bear()], ctx)
    assert series.iloc[0] == 0
    assert (series.iloc[10:] == 1).all()


# ------------------------------------------------ out-of-fold coverage (roadmap item C2)


def _scored_mask(n: int, splits: int) -> np.ndarray:
    scored = np.zeros(n, dtype=bool)
    for _train, val in purged_embargoed_splits(n, n_splits=splits, purge_gap=5, embargo_gap=5):
        scored[val] = True
    return scored


def test_more_folds_score_an_earlier_part_of_the_sample() -> None:
    """The warm-up block is why fold 1 never received an out-of-fold probability."""
    n = 600
    default_mask = _scored_mask(n, splits=2)
    wider_mask = _scored_mask(n, splits=6)

    # The default (fast-mode) split leaves the first third unscored: that is the defect.
    assert default_mask[: n // 3].sum() == 0
    # Six folds start scoring earlier and cover most of the window.
    assert int(np.argmax(wider_mask)) < int(np.argmax(default_mask))
    assert wider_mask.mean() > 0.8
    assert wider_mask.sum() > default_mask.sum()


def test_fit_and_evaluate_accepts_a_wider_out_of_fold_request() -> None:
    rng = np.random.default_rng(3)
    n = 260
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    # A real relationship, so the folds have something to learn.
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int))
    suite = TabularModelSuite()

    default = suite.fit_and_evaluate(X, y, X.iloc[[-1]], fast_mode=True)
    wider = suite.fit_and_evaluate(X, y, X.iloc[[-1]], fast_mode=True, n_splits=6)

    default_cov = float(np.mean([ev.oof_mask.mean() for ev in default.values()]))
    wider_cov = float(np.mean([ev.oof_mask.mean() for ev in wider.values()]))
    assert wider_cov > default_cov
    for ev in wider.values():
        assert ev.oof_mask.shape == (n,)
        assert ev.oof_probs.shape == (n,)


# --------------------------------------------------- fabricated feature characterization


def test_unavailable_context_features_are_constant_placeholders() -> None:
    """Documented limitation, not desired behaviour.

    ``india_vix_level`` and ``market_breadth_pct`` have no historical feed, so the engineer
    writes a fixed placeholder for every row, and ``sector_momentum_pct`` is an exact copy of
    ``ret_10 * 100``.  All three therefore carry no independent information.  The Phase-2
    ablation study measures the cost; removing them is a roadmap item, not a silent change.
    """
    feats = FeatureEngineer().build_features(_enriched_frame())
    assert feats["india_vix_level"].nunique() == 1
    assert feats["market_breadth_pct"].nunique() == 1
    assert np.allclose(
        feats["sector_momentum_pct"].to_numpy(),
        (feats["ret_10"].fillna(0.0) * 100.0).to_numpy(),
        atol=1e-9,
    )


# ------------------------------------------ Task 2: HTF conflict and probability segments


def _diag_trade(ret: float, **kw):
    from edge_discovery import DiagTrade

    base = dict(
        symbol="TEST",
        horizon="short_term",
        strategy="S",
        side="BUY",
        signal_date="2024-01-01",
        entry_time="2024-01-02",
        exit_time="2024-01-05",
        entry_price=100.0,
        exit_price=100.0,
        quantity=10,
        pnl=ret * 1000.0,
        return_pct=ret,
        exit_reason="TARGET_HIT",
        regime="TRENDING_BULLISH",
        trend_state="UPTREND",
        entry_type="BREAKOUT",
        holding_bars=3,
        mfe_pct=2.0,
        mae_pct=-1.0,
        stop_distance_pct=2.0,
        planned_rr=1.0,
        r_multiple=ret / 2.0,
        execution_cost_inr=100.0,
        cost_bps=30.0,
        ml_prob=0.4,
        atr_pct=1.5,
        weekday="Tuesday",
        signal_idx=kw.pop("signal_idx", 1),
    )
    base.update(kw)
    return DiagTrade(**base)


def test_htf_conflict_is_measured_not_skipped() -> None:
    """Task 2 asks whether higher-timeframe conflict explains losses.

    The previous harness defined the predicate as a constant ``None`` and skipped it, so the
    question was never answered.  Conflict is BUY against a BEARISH HTF bias (and vice versa);
    a NEUTRAL bias is neither aligned nor conflicting.
    """
    from phase2_validation import failure_patterns

    trades = [
        _diag_trade(-2.0, symbol="AAA", signal_idx=1, side="BUY"),
        _diag_trade(2.0, symbol="AAA", signal_idx=2, side="BUY"),
        _diag_trade(-1.0, symbol="BBB", signal_idx=3, side="SELL"),
        _diag_trade(1.0, symbol="BBB", signal_idx=4, side="BUY"),
    ]
    htf = {
        ("AAA", "short_term", 1): "BEARISH",  # BUY into bearish HTF -> conflicted
        ("AAA", "short_term", 2): "BULLISH",  # BUY with bullish HTF -> aligned
        ("BBB", "short_term", 3): "BULLISH",  # SELL into bullish HTF -> conflicted
        ("BBB", "short_term", 4): "NEUTRAL",  # no evidence -> not counted as conflict
    }
    rows = failure_patterns(trades, {}, htf)
    assert "htf_conflict" in rows
    assert rows["htf_conflict"]["trades"] == 2
    assert rows["htf_conflict"]["expectancy_pct"] == pytest.approx(-1.5)
    # Without a bias map the pattern must be absent, not silently counted as zero.
    assert "htf_conflict" not in failure_patterns(trades, {})


def test_htf_confirmation_bucket_labels_alignment() -> None:
    from phase2_validation import _htf_confirmation_bucket

    htf = {("X", "short_term", 1): "BULLISH", ("X", "short_term", 2): "BEARISH", ("X", "short_term", 3): "NEUTRAL"}
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="short_term", signal_idx=1, side="BUY")) == "ALIGNED"
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="short_term", signal_idx=1, side="SELL")) == "CONFLICT"
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="short_term", signal_idx=2, side="SELL")) == "ALIGNED"
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="short_term", signal_idx=3, side="BUY")) == "NEUTRAL"
    # Missing evidence is neutral, never conflict.
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="short_term", signal_idx=99, side="BUY")) == "NEUTRAL"
    # A bias recorded for a *different* horizon must not leak across.
    assert _htf_confirmation_bucket(htf, SimpleNamespace(symbol="X", horizon="general", signal_idx=1, side="BUY")) == "NEUTRAL"


def test_ml_prob_bucket_keeps_missing_predictions_distinct() -> None:
    """A candidate with no out-of-fold probability is 'UNKNOWN', not a low-confidence bucket."""
    from phase2_validation import _ml_prob_bucket

    values = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36]
    trades = [_diag_trade(0.0, signal_idx=i, ml_prob=v) for i, v in enumerate(values)]
    trades.append(_diag_trade(0.0, signal_idx=99, ml_prob=None))
    bucket = _ml_prob_bucket(trades)
    assert bucket(trades[-1]) == "UNKNOWN"
    assert {bucket(t) for t in trades[:-1]} == {"LOW", "MID", "HIGH"}
