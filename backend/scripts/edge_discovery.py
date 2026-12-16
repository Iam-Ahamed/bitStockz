"""Edge-discovery diagnostics: why is net expectancy below zero after Indian costs?

``arbitration_metrics.py`` answers *how much* the delivered signals earn.  This harness
answers *why*, and searches for a structurally justified fix:

  1. records every arbitrated candidate with the metadata the backtest engine discards
     (owning strategy, entry type, planned R:R, ATR %, causal regime, trend state, ML
     probability, blocked stage, weekday);
  2. replays it with a simulator that mirrors ``BacktestingEngine`` bar for bar
     (next-open entry, ATR stop, gap-through-stop, time stop, full DELIVERY costs) and
     additionally records MFE / MAE, realized R multiple and cost in bps;
  3. values every arbitration stage by the counterfactual expectancy of the trades it
     blocked;
  4. sweeps exit and cost assumptions *one change at a time*;
  5. splits the window into three chronological folds and reports bootstrap confidence
     intervals, so a result must survive out of sample to count;
  6. audits the ML layer (Brier, log loss, ROC-AUC, PR-AUC, calibration bins, feature
     importance, feature drift).

The simulator is checked against the real engine on the base configuration: if the two
trade counts differ, the harness reports it and the report must not claim equivalence.

Nothing here changes production behaviour; it is measurement only.

Usage:
    ./.venv/Scripts/python.exe scripts/edge_discovery.py --json ../docs/edge_discovery_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (BACKEND_ROOT, BACKEND_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.engines.arbitration.arbiter import SignalArbiter  # noqa: E402
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig  # noqa: E402
from app.engines.backtesting.engine import BacktestingEngine  # noqa: E402
from app.engines.ml.features import FeatureEngineer  # noqa: E402
from app.engines.ml.models_tabular import TabularModelSuite  # noqa: E402
from app.engines.risk.manager import RiskManagementEngine  # noqa: E402
from app.engines.strategies.base import StrategyContext  # noqa: E402
from app.engines.strategies.registry import StrategyRegistry  # noqa: E402
from app.engines.technical.indicators import TechnicalAnalysisEngine  # noqa: E402
from app.schemas.signal import SignalAction  # noqa: E402

from baseline_metrics import (  # noqa: E402
    ATR_STOP_MULT,
    BASELINE_END,
    BASELINE_HORIZONS,
    BASELINE_START,
    BASELINE_UNIVERSE,
    HOLD_BARS,
    INITIAL_CAPITAL,
    TARGET_PCT,
    _fetch,
)
from arbitration_metrics import (  # noqa: E402
    HARNESS_CONFIDENCE,
    WARMUP_BARS,
    _HORIZON_TYPE,
    _NullStore,
    _benchmark,
    _htf_bias_series,
    _regime_series,
    _signal,
    _weekly,
    summarize_funnel,
    trigger_entry_type,
)

MIN_SEGMENT_TRADES = 30
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 7
FOLDS = 3
# Out-of-fold folds.  More folds shrink the unscored warm-up block at the start of the sample,
# which is what stopped fold 1 from ever receiving a delivered trade.  The default of 2 folds
# (used by fast_mode) leaves the first third unscored.
ML_SPLITS = 6


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------
@dataclass
class Entry:
    """One arbitrated candidate, with the signal-bar evidence needed to replay it."""

    symbol: str
    horizon: str
    strategy: str
    side: str
    signal_date: str
    signal_idx: int
    entry_idx: int
    entry_type: str
    regime: str
    trend_state: str
    atr: float
    atr_pct: float
    close: float
    stop_distance_pct: float
    planned_rr: float
    plan_stop: float
    plan_target: float
    ml_prob: Optional[float]
    blocked_stage: Optional[str]
    action: str
    htf_bias: str
    weekday: str


@dataclass
class DiagTrade:
    symbol: str
    horizon: str
    strategy: str
    side: str
    signal_date: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    return_pct: float
    exit_reason: str
    regime: str
    trend_state: str
    entry_type: str
    holding_bars: int
    mfe_pct: float
    mae_pct: float
    stop_distance_pct: float
    planned_rr: float
    r_multiple: float
    execution_cost_inr: float
    cost_bps: float
    ml_prob: Optional[float]
    atr_pct: float
    weekday: str
    signal_idx: int = -1


@dataclass(frozen=True)
class ExitConfig:
    """One exit / cost assumption set. Only one field should change per experiment."""

    name: str
    atr_stop_mult: float = ATR_STOP_MULT
    target_mode: str = "pct"  # pct | r | none | plan
    target_pct: float = 0.025
    target_r: float = 2.0
    max_holding_bars: int = 7
    trail_atr_mult: Optional[float] = None
    trail_after_r: float = 0.0
    break_even_at_r: Optional[float] = None
    cost_scale: float = 1.0


# --------------------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion, in percent."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (round(max(0.0, centre - half) * 100.0, 2), round(min(1.0, centre + half) * 100.0, 2))


def bootstrap_ci(
    values: Sequence[float], draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED
) -> Dict[str, float]:
    """Percentile bootstrap 95% CI of the mean of ``values``."""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) < 5:
        return {"mean": round(float(arr.mean()), 3) if len(arr) else 0.0, "lo": 0.0, "hi": 0.0, "n": int(len(arr))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 3),
        "lo": round(float(np.percentile(means, 2.5)), 3),
        "hi": round(float(np.percentile(means, 97.5)), 3),
        "n": int(len(arr)),
    }


def _sharpe(trades: Sequence[DiagTrade]) -> float:
    if len(trades) < 5:
        return 0.0
    s = pd.Series(
        [t.pnl for t in trades], index=pd.to_datetime([t.exit_time for t in trades])
    ).sort_index()
    daily = s.groupby(level=0).sum() / INITIAL_CAPITAL
    if len(daily) < 5 or daily.std(ddof=1) <= 0:
        return 0.0
    return round(float(daily.mean() / daily.std(ddof=1) * math.sqrt(252)), 2)


def _max_drawdown(trades: Sequence[DiagTrade]) -> float:
    if not trades:
        return 0.0
    s = pd.Series(
        [t.pnl for t in trades], index=pd.to_datetime([t.exit_time for t in trades])
    ).sort_index()
    equity = INITIAL_CAPITAL + s.cumsum()
    peak = equity.cummax()
    dd = (peak - equity) / peak * 100.0
    return round(float(dd.max()), 2)


def segment_metrics(trades: Sequence[DiagTrade]) -> Dict[str, Any]:
    """Net-of-cost statistics for one segment, plus CIs and excursion averages."""
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "avg_mfe_pct": 0.0,
            "avg_mae_pct": 0.0,
            "total_costs_inr": 0.0,
            "avg_cost_bps": 0.0,
            "avg_holding_bars": 0.0,
            "win_rate_ci95_pct": [0.0, 0.0],
            "expectancy_ci95_pct": [0.0, 0.0],
            "payoff_ratio": 0.0,
            "significant": False,
        }
    rets = np.array([t.return_pct for t in trades], dtype=float)
    wins = [t for t in trades if t.return_pct > 0]
    losses = [t for t in trades if t.return_pct <= 0]
    win_rets = np.array([t.return_pct for t in wins], dtype=float)
    loss_rets = np.array([abs(t.return_pct) for t in losses], dtype=float)
    gross_win = float(sum(max(t.pnl, 0.0) for t in trades))
    gross_loss = float(sum(abs(min(t.pnl, 0.0)) for t in trades))
    p_win = len(wins) / n
    ci = bootstrap_ci(rets.tolist())
    wci = wilson_interval(len(wins), n)
    return {
        "trades": n,
        "win_rate_pct": round(p_win * 100.0, 2),
        "win_rate_ci95_pct": list(wci),
        "avg_win_pct": round(float(win_rets.mean()), 3) if len(win_rets) else 0.0,
        "avg_loss_pct": round(float(loss_rets.mean()), 3) if len(loss_rets) else 0.0,
        "expectancy_pct": round(float(rets.mean()), 3),
        "expectancy_ci95_pct": [ci["lo"], ci["hi"]],
        "payoff_ratio": round(float(win_rets.mean()) / float(loss_rets.mean()), 3)
        if len(win_rets) and len(loss_rets) and loss_rets.mean() > 0
        else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.99 if gross_win > 0 else 0.0),
        "max_drawdown_pct": _max_drawdown(trades),
        "sharpe": _sharpe(trades),
        "avg_mfe_pct": round(float(np.mean([t.mfe_pct for t in trades])), 3),
        "avg_mae_pct": round(float(np.mean([t.mae_pct for t in trades])), 3),
        "total_costs_inr": round(float(sum(t.execution_cost_inr for t in trades)), 2),
        "avg_cost_bps": round(float(np.mean([t.cost_bps for t in trades])), 2),
        "avg_holding_bars": round(float(np.mean([t.holding_bars for t in trades])), 2),
        "significant": n >= MIN_SEGMENT_TRADES,
    }


def write_cache(path: str | Path, payload: Any) -> Path:
    """Write the candidate cache, creating parent directories first.

    The docs advertise ``--cache docs/.cache_edge_discovery.json`` but the harness is run from
    ``backend/``; the bare ``Path(...).write_text`` raised ``FileNotFoundError`` when that
    directory did not exist under the CWD. Creating the parents makes the saved-cache
    workflow (needed for every Phase-2 replay) work from any directory.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, default=str), encoding="utf-8")
    return p


def _group(
    trades: Sequence[DiagTrade], key: Callable[[DiagTrade], str], limit: int = 60
) -> Dict[str, Any]:
    buckets: Dict[str, List[DiagTrade]] = defaultdict(list)
    for t in trades:
        buckets[str(key(t))].append(t)
    rows = {k: segment_metrics(v) for k, v in buckets.items()}
    ordered = dict(sorted(rows.items(), key=lambda kv: (-kv[1]["trades"], kv[0])))
    return dict(list(ordered.items())[:limit])


def tercile(values: Sequence[float]) -> Callable[[float], str]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) < 9:
        return lambda _v: "ALL"
    lo, hi = np.percentile(arr, [33.333, 66.667])
    return lambda v: "LOW" if v <= lo else ("MID" if v <= hi else "HIGH")


def fold_labels(dates: Sequence[str], folds: int = FOLDS) -> Callable[[str], str]:
    """Chronological fold label for an ISO date string (no randomness, no shuffling)."""
    if not dates:
        return lambda _d: "F0"
    stamps = pd.to_datetime(pd.Series(list(dates))).sort_values()
    edges = [stamps.iloc[min(len(stamps) - 1, int(len(stamps) * (i + 1) / folds))] for i in range(folds - 1)]
    edges = [pd.Timestamp(e) for e in edges]

    def label(date_str: str) -> str:
        ts = pd.Timestamp(date_str)
        for i, edge in enumerate(edges):
            if ts <= edge:
                return f"F{i + 1}"
        return f"F{folds}"

    return label


# --------------------------------------------------------------------------------------
# Trade simulator (mirrors BacktestingEngine.run_signal_series_backtest)
# --------------------------------------------------------------------------------------
def simulate(
    enriched: pd.DataFrame,
    entries: Sequence[Entry],
    config: ExitConfig,
    initial_capital: float = INITIAL_CAPITAL,
) -> List[DiagTrade]:
    """Replay arbitrated entries with next-open execution, full costs and no lookahead.

    Exit rules, ATR stop, gap-through-stop handling, position sizing and the cost model are
    identical to ``BacktestingEngine.run_signal_series_backtest``; this function only adds
    per-trade diagnostics (MFE, MAE, R multiple, strategy, entry type) and the optional
    trailing / break-even / R-multiple exits used by the experiment sweep.
    """
    if enriched is None or len(enriched) < 40 or not entries:
        return []
    cost_calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    avg_turnover = (
        (enriched["close"] * enriched["volume"]).rolling(20, min_periods=1).mean().to_numpy()
    )
    index = enriched.index
    capital = initial_capital
    out: List[DiagTrade] = []
    last_exit_idx = -1

    for e in sorted(entries, key=lambda x: (x.entry_idx, x.signal_idx)):
        i0 = int(e.entry_idx)
        if i0 < 1 or i0 >= len(index):
            continue
        if i0 <= last_exit_idx:
            continue  # already in a position on this bar
        row = enriched.iloc[i0]
        raw_entry = float(row["open"])
        atr = float(e.atr)
        if raw_entry <= 0 or atr <= 0:
            continue
        side = "BUY" if e.side == "BUY" else "SELL"
        if config.target_mode == "plan" and e.plan_stop > 0 and e.plan_target > 0:
            # The production exit rule: the risk plan's own stop and target_1.
            stop = float(e.plan_stop)
            target = float(e.plan_target)
        else:
            stop = raw_entry - config.atr_stop_mult * atr if side == "BUY" else raw_entry + config.atr_stop_mult * atr
            target = None
        risk_per_share = max(abs(raw_entry - stop), 0.01)
        if target is not None:
            pass
        elif config.target_mode == "r":
            target = (
                raw_entry + config.target_r * risk_per_share
                if side == "BUY"
                else raw_entry - config.target_r * risk_per_share
            )
        elif config.target_mode == "none":
            target = math.inf if side == "BUY" else -math.inf
        else:
            target = (
                raw_entry * (1.0 + config.target_pct)
                if side == "BUY"
                else raw_entry * (1.0 - config.target_pct)
            )

        qty = min(int((capital * 0.01) // risk_per_share), int((capital * 0.2) // max(raw_entry, 1.0)))
        if qty <= 0:
            continue
        turnover = float(avg_turnover[i0 - 1]) if np.isfinite(avg_turnover[i0 - 1]) else 50_000_000.0
        leg_in = cost_calc.calculate_leg(
            side=side, gross_price=raw_entry, quantity=qty,
            avg_bar_turnover_inr=turnover, is_opening=True, mode="DELIVERY",
        )

        exit_raw = 0.0
        exit_reason = ""
        exit_idx = i0
        mfe = 0.0
        mae = 0.0
        stop_now = stop
        be_done = False

        for j in range(i0, len(index)):
            bar = enriched.iloc[j]
            high = float(bar["high"])
            low = float(bar["low"])
            open_ = float(bar["open"])
            close_ = float(bar["close"])
            # Favourable / adverse excursion in percent: MFE >= 0, MAE <= 0.
            favourable = (high / raw_entry - 1.0) * 100.0 if side == "BUY" else (raw_entry / low - 1.0) * 100.0
            adverse = (low / raw_entry - 1.0) * 100.0 if side == "BUY" else (raw_entry / high - 1.0) * 100.0
            mfe = max(mfe, favourable)
            mae = min(mae, adverse)

            if side == "BUY":
                if j > i0 and open_ <= stop_now:
                    exit_raw, exit_reason = open_, "GAP_THROUGH_STOP"
                elif low <= stop_now:
                    exit_raw, exit_reason = stop_now, "STOP_LOSS"
                elif high >= target:
                    exit_raw, exit_reason = target, "TARGET_HIT"
            else:
                if j > i0 and open_ >= stop_now:
                    exit_raw, exit_reason = open_, "GAP_THROUGH_STOP"
                elif high >= stop_now:
                    exit_raw, exit_reason = stop_now, "STOP_LOSS"
                elif low <= target:
                    exit_raw, exit_reason = target, "TARGET_HIT"

            if exit_raw:
                exit_idx = j
                break
            if (j - i0) >= config.max_holding_bars:
                exit_raw, exit_reason, exit_idx = close_, "TIME_STOP", j
                break

            # Trailing / break-even updates apply from the NEXT bar only (no same-bar rebuild).
            atr_now = float(bar.get("atr_14") or atr)
            excursion_r = (
                (close_ - raw_entry) / risk_per_share
                if side == "BUY"
                else (raw_entry - close_) / risk_per_share
            )
            if config.break_even_at_r is not None and not be_done and excursion_r >= config.break_even_at_r:
                stop_now = raw_entry
                be_done = True
            if config.trail_atr_mult is not None and excursion_r >= config.trail_after_r:
                trail = (
                    close_ - config.trail_atr_mult * atr_now
                    if side == "BUY"
                    else close_ + config.trail_atr_mult * atr_now
                )
                stop_now = max(stop_now, trail) if side == "BUY" else min(stop_now, trail)

        if not exit_raw:
            exit_raw, exit_reason, exit_idx = float(enriched.iloc[-1]["close"]), "OPEN_AT_END", len(index) - 1

        exit_side = "SELL" if side == "BUY" else "BUY"
        turnover_exit = float(avg_turnover[min(exit_idx - 1, len(avg_turnover) - 1)]) if exit_idx > 0 else turnover
        leg_out = cost_calc.calculate_leg(
            side=exit_side, gross_price=exit_raw, quantity=qty,
            avg_bar_turnover_inr=turnover_exit, is_opening=False, mode="DELIVERY",
        )
        gross_pnl = (exit_raw - raw_entry) * qty if side == "BUY" else (raw_entry - exit_raw) * qty
        total_cost = (leg_in.total_cost_inr + leg_out.total_cost_inr) * config.cost_scale
        net_pnl = gross_pnl - total_cost
        notional = max(raw_entry * qty, 1.0)
        capital += net_pnl
        last_exit_idx = exit_idx
        out.append(
            DiagTrade(
                symbol=e.symbol,
                horizon=e.horizon,
                strategy=e.strategy,
                side=side,
                signal_date=e.signal_date,
                entry_time=str(index[i0]),
                exit_time=str(index[exit_idx]),
                entry_price=round(raw_entry, 2),
                exit_price=round(float(exit_raw), 2),
                quantity=qty,
                pnl=round(net_pnl, 2),
                return_pct=round(net_pnl / notional * 100.0, 3),
                exit_reason=exit_reason,
                regime=e.regime,
                trend_state=e.trend_state,
                entry_type=e.entry_type,
                holding_bars=max(1, exit_idx - i0),
                mfe_pct=round(mfe, 3),
                mae_pct=round(mae, 3),
                stop_distance_pct=round(e.stop_distance_pct, 3),
                planned_rr=round(e.planned_rr, 3),
                r_multiple=round(net_pnl / notional * 100.0 / max(e.stop_distance_pct, 1e-9), 2),
                execution_cost_inr=round(total_cost, 2),
                cost_bps=round(total_cost / notional * 10_000.0, 2),
                ml_prob=e.ml_prob,
                atr_pct=round(e.atr_pct, 3),
                weekday=e.weekday,
                signal_idx=int(e.signal_idx),
            )
        )
    return out


def simulate_all(
    enriched_by_symbol: Dict[str, pd.DataFrame],
    entries: Sequence[Entry],
    config: ExitConfig,
) -> List[DiagTrade]:
    by_run: Dict[Tuple[str, str], List[Entry]] = defaultdict(list)
    for e in entries:
        by_run[(e.symbol, e.horizon)].append(e)
    out: List[DiagTrade] = []
    for (symbol, _horizon), items in by_run.items():
        df = enriched_by_symbol.get(symbol)
        if df is None:
            continue
        out.extend(simulate(df, items, config))
    out.sort(key=lambda t: t.exit_time)
    return out


# --------------------------------------------------------------------------------------
# ML audit
# --------------------------------------------------------------------------------------
def compute_causal_base_rates(y_masked: np.ndarray) -> np.ndarray:
    """Expanding mean of strictly prior OOF labels (no bar-i lookahead)."""
    n = len(y_masked)
    if n == 0:
        return np.array([], dtype=float)
    cum = np.cumsum(y_masked, dtype=float)
    prior_sum = np.concatenate(([0.0], cum[:-1]))
    counts = np.arange(n, dtype=float)
    return np.where(counts > 0, prior_sum / np.maximum(counts, 1.0), 0.5)


def compute_ohlcv_snapshot_hash(datasets: Dict[str, pd.DataFrame]) -> str:
    """Return a deterministic SHA-256 fingerprint of an OHLCV dataset dict."""
    h = hashlib.sha256()
    for sym in sorted(datasets):
        df = datasets[sym]
        if df.empty:
            h.update(f"{sym}:0\n".encode("utf-8"))
            continue
        close_sum = round(float(df["close"].sum()), 6) if "close" in df.columns else 0.0
        h.update(f"{sym}:{len(df)}:{df.index[0]}:{df.index[-1]}:{close_sum}\n".encode("utf-8"))
    return h.hexdigest()


def verify_cache_snapshot_hash(cached: Dict[str, Any], datasets: Dict[str, pd.DataFrame]) -> None:
    """Fail if a candidate cache carries an OHLCV snapshot hash that mismatches datasets."""
    expected = cached.get("ohlcv_snapshot_hash")
    if not expected:
        return
    actual = compute_ohlcv_snapshot_hash(datasets)
    if actual != expected:
        raise ValueError(
            f"Candidate cache OHLCV snapshot hash mismatch (expected {expected[:12]}, got {actual[:12]}). "
            "Refetch or regenerate the cache before replaying positional bar indices."
        )


def _ml_fit(
    enriched: pd.DataFrame, ml_splits: int = ML_SPLITS
) -> Tuple[Dict[pd.Timestamp, float], Dict[pd.Timestamp, float], Dict[pd.Timestamp, int], Dict[str, Any]]:
    """Out-of-fold calibrated probabilities, causal base rate, labels and audit metrics."""
    fe = FeatureEngineer()
    suite = TabularModelSuite()
    try:
        X, _y_dir, y_t1, _y_fwd, _x_latest = fe.prepare_supervised_dataset(enriched, "short_term")
    except Exception as exc:
        return {}, {}, {}, {"error": f"{type(exc).__name__}: {exc}"}
    if len(X) < 120 or y_t1.nunique() < 2:
        return {}, {}, {}, {"skipped": f"n={len(X)} classes={int(y_t1.nunique())}"}
    try:
        evals = suite.fit_and_evaluate(X, y_t1, X.iloc[[-1]], fast_mode=True, n_splits=ml_splits)
    except Exception as exc:
        return {}, {}, {}, {"error": f"fit {type(exc).__name__}: {exc}"}

    probs: List[np.ndarray] = []
    mask = np.zeros(len(X), dtype=bool)
    importances: List[np.ndarray] = []
    per_model: Dict[str, Any] = {}
    for name, ev in evals.items():
        m = np.asarray(ev.oof_mask, dtype=bool)
        if m.sum() < 20:
            continue
        raw = getattr(ev, "oof_calibrated_probs", None)
        p = np.asarray(raw if raw is not None and np.size(raw) else ev.oof_probs, dtype=float)
        probs.append(np.clip(p, 0.01, 0.99))
        mask |= m
        model = getattr(ev, "fitted_model", None)
        imp = getattr(model, "feature_importances_", None) if model is not None else None
        if imp is not None and len(imp) == X.shape[1]:
            importances.append(np.asarray(imp, dtype=float))
        per_model[name] = {
            "is_calibrated": bool(getattr(ev, "is_calibrated", False)),
            "auc": round(float(ev.auc), 4) if getattr(ev, "auc", None) is not None else None,
            "accuracy": round(float(ev.accuracy), 4) if getattr(ev, "accuracy", None) is not None else None,
        }
    if not probs:
        return {}, {}, {}, {"skipped": "no OOS folds"}

    ensemble = np.mean(np.vstack(probs), axis=0)
    idx = X.index
    y_arr = y_t1.to_numpy(dtype=int)
    mask_idx = [i for i in range(len(idx)) if mask[i]]
    p_masked = ensemble[mask]
    y_masked = y_arr[mask]
    probs_by_ts = {idx[i]: float(ensemble[i]) for i in mask_idx}
    labels_by_ts = {idx[i]: int(y_masked[k]) for k, i in enumerate(mask_idx)}
    running = compute_causal_base_rates(y_masked)
    base_by_ts = {idx[i]: float(r) for i, r in zip(mask_idx, running)}

    from sklearn.metrics import (  # local import: heavy optional dependency
        average_precision_score,
        log_loss,
        roc_auc_score,
    )

    base = float(np.mean(y_masked))
    eps = 1e-9
    brier = float(np.mean((p_masked - y_masked) ** 2))
    try:
        auc = float(roc_auc_score(y_masked, p_masked))
        pr_auc = float(average_precision_score(y_masked, p_masked))
        ll = float(log_loss(y_masked, np.clip(p_masked, eps, 1 - eps), labels=[0, 1]))
    except Exception:
        auc = pr_auc = ll = 0.0
    pred = (p_masked >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_masked == 1)).sum())
    fp = int(((pred == 1) & (y_masked == 0)).sum())
    fn = int(((pred == 0) & (y_masked == 1)).sum())
    bins: List[Dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, 6)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p_masked >= lo) & (p_masked < hi if hi < 1.0 else p_masked <= hi)
        if sel.sum() >= 10:
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(sel.sum()),
                    "predicted": round(float(p_masked[sel].mean()), 4),
                    "actual": round(float(y_masked[sel].mean()), 4),
                }
            )

    imp_top: Dict[str, float] = {}
    if importances:
        mean_imp = np.mean(np.vstack(importances), axis=0)
        order = np.argsort(mean_imp)[::-1][:10]
        imp_top = {str(X.columns[i]): round(float(mean_imp[i]), 4) for i in order}

    oof_dates = [idx[i] for i in range(len(idx)) if mask[i]]
    meta = {
        "n_oos": int(mask.sum()),
        "oof_splits": int(ml_splits),
        "oof_coverage_pct": round(float(mask.mean()) * 100.0, 2),
        "oof_first_date": str(oof_dates[0].date()) if oof_dates else None,
        "oof_last_date": str(oof_dates[-1].date()) if oof_dates else None,
        "base_rate": round(base, 4),
        "mean_probability": round(float(p_masked.mean()), 4),
        "brier": round(brier, 4),
        "brier_skill_vs_base_rate": round(1.0 - brier / max(float(np.mean((base - y_masked) ** 2)), eps), 4),
        "log_loss": round(ll, 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "accuracy": round(float((pred == y_masked).mean()), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "calibration": bins,
        "top_features": imp_top,
        "per_model": per_model,
    }
    return probs_by_ts, base_by_ts, labels_by_ts, meta


def psi(first: np.ndarray, second: np.ndarray, bins: int = 5) -> float:
    """Population stability index between two halves of one feature."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return 0.0
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    pa = np.clip(pa / max(pa.sum(), 1), 1e-6, None)
    pb = np.clip(pb / max(pb.sum(), 1), 1e-6, None)
    return round(float(np.sum((pb - pa) * np.log(pb / pa))), 4)


def _drift(enriched: pd.DataFrame, features: Sequence[str]) -> Dict[str, float]:
    half = len(enriched) // 2
    out: Dict[str, float] = {}
    for f in features:
        if f in enriched.columns:
            out[f] = psi(enriched[f].iloc[:half].to_numpy(), enriched[f].iloc[half:].to_numpy())
    return out


# --------------------------------------------------------------------------------------
# Candidate extraction (arbiter replay, one pass)
# --------------------------------------------------------------------------------------
def _trend_state(row: pd.Series) -> str:
    ema50 = row.get("ema_50")
    ema200 = row.get("ema_200")
    if ema50 is None or ema200 is None or not np.isfinite(ema50) or not np.isfinite(ema200):
        return "UNKNOWN"
    if ema50 > ema200 * 1.002:
        return "UPTREND"
    if ema50 < ema200 * 0.998:
        return "DOWNTREND"
    return "SIDEWAYS"


def collect_entries(
    symbol: str,
    enriched: pd.DataFrame,
    weekly: pd.DataFrame,
    registry: StrategyRegistry,
    horizon: str,
    bench_enriched: pd.DataFrame,
    ml_bundle: Tuple[Dict[pd.Timestamp, float], Dict[pd.Timestamp, float]],
) -> Tuple[List[Entry], Dict[str, Any]]:
    """Replay every bar through the real arbiter and keep what the ledger would forget."""
    tech_engine = TechnicalAnalysisEngine()
    risk_engine = RiskManagementEngine()
    index = enriched.index
    ml_probs, ml_base = ml_bundle

    ctx = StrategyContext(
        symbol=symbol, timeframe="1d", enriched_df=enriched,
        technical=tech_engine.summarize(enriched), price_action={}, smc={}, ict={}, horizon=horizon,
    )
    series: Dict[str, pd.Series] = {}
    errors: Dict[str, str] = {}
    for strat in registry.list_strategies(horizon=horizon):
        try:
            sig = strat.signal_series(ctx)
        except Exception as exc:
            errors[strat.strategy_name] = f"{type(exc).__name__}: {exc}"
            continue
        series[strat.strategy_name] = pd.Series(sig, index=index).fillna(0).astype(int)
    if not series:
        return [], {"symbol": symbol, "horizon": horizon, "skipped": "no strategy series", "errors": errors}

    regimes = _regime_series(bench_enriched, index)
    htf = _htf_bias_series(enriched, weekly, index, horizon)
    arbiter = SignalArbiter(state_store=_NullStore())
    arbiter.reset()

    prior_high_20 = enriched["high"].shift(1).rolling(20, min_periods=5).max()
    prior_low_20 = enriched["low"].shift(1).rolling(20, min_periods=5).min()
    turnover = (enriched["close"] * enriched["volume"]).rolling(20, min_periods=5).mean()
    names = list(series)
    entries: List[Entry] = []
    records: List[Dict[str, Any]] = []

    for i in range(WARMUP_BARS, len(index) - 1):
        ts = index[i]
        fired = [n for n in names if int(series[n].iloc[i]) != 0]
        if not fired:
            continue
        name = fired[0]
        raw = int(series[name].iloc[i])
        direction = "BULLISH" if raw > 0 else "BEARISH"
        action = SignalAction.BUY if raw > 0 else SignalAction.SELL
        close = float(enriched["close"].iloc[i])
        atr = float(enriched["atr_14"].iloc[i] or 0.0)
        ema_20 = float(enriched["ema_20"].iloc[i] or close)
        rel_vol = float(enriched["relative_volume"].iloc[i] or 1.0)
        entry_type = trigger_entry_type(
            direction=direction, close=close, high=float(enriched["high"].iloc[i]),
            low=float(enriched["low"].iloc[i]), ema_20=ema_20,
            prior_high_20=float(prior_high_20.iloc[i] or close),
            prior_low_20=float(prior_low_20.iloc[i] or close), rel_vol=rel_vol,
        )
        setup = {"strategy_name": name, "direction": direction, "confirmed": True, "selection_score": 0.0}
        gate = risk_engine.evaluate_risk_gate(
            action=action, entry_price=close, atr_14=max(atr, close * 0.004),
            horizon=_HORIZON_TYPE.get(horizon), avg_daily_turnover_inr=float(turnover.iloc[i] or 50_000_000.0),
            regime=regimes.get(ts, "UNKNOWN"), strategy_setup=setup,
        )
        plan = gate["plan"]
        plan.entry_type = entry_type
        sig = _signal(
            symbol=symbol, horizon=horizon, action=action, strategy_name=name,
            entry_type=entry_type, plan=plan, regime=regimes.get(ts, "UNKNOWN"), ts=ts,
        )
        prob = ml_probs.get(ts)
        ml_evidence: Dict[str, Any] = {}
        if prob is not None:
            ml_evidence["bullish_probability"] = prob
            if ts in ml_base:
                ml_evidence["positive_rate"] = ml_base[ts]
        res = arbiter.arbitrate(
            symbol=symbol, exchange="NSE", horizon=horizon, candidate_action=action,
            confidence=HARNESS_CONFIDENCE, regime=regimes.get(ts, "UNKNOWN"),
            htf_bias=htf.get(ts, "NEUTRAL"), signal=sig, setup=setup,
            technical={"close": close}, ml=ml_evidence, is_stale=False,
            price=close, now=ts.to_pydatetime(),
        )
        records.append(
            {
                "date": str(ts.date()), "strategy": name, "candidate": action.value,
                "action": res.action.value, "blocked_stage": res.blocked_stage,
                "lifecycle_state": res.lifecycle_state, "hysteresis_rule": res.hysteresis_rule,
            }
        )
        plan_stop = float(plan.stop_loss or 0.0)
        plan_target = float(plan.target_1 or 0.0)
        stop_distance = abs(close - plan_stop) if plan_stop > 0 else max(atr * ATR_STOP_MULT, 1e-9)
        entries.append(
            Entry(
                symbol=symbol,
                horizon=horizon,
                strategy=name,
                side=action.value,
                signal_date=str(ts.date()),
                signal_idx=i,
                entry_idx=i + 1,
                entry_type=entry_type,
                regime=regimes.get(ts, "UNKNOWN"),
                trend_state=_trend_state(enriched.iloc[i]),
                atr=atr,
                atr_pct=atr / close * 100.0 if close else 0.0,
                close=close,
                stop_distance_pct=stop_distance / close * 100.0 if close else 0.0,
                planned_rr=float(plan.risk_reward_ratio or 0.0),
                plan_stop=plan_stop,
                plan_target=plan_target,
                ml_prob=prob,
                blocked_stage=res.blocked_stage,
                action=res.action.value,
                htf_bias=htf.get(ts, "NEUTRAL"),
                weekday=ts.day_name(),
            )
        )
    return entries, {
        "symbol": symbol,
        "horizon": horizon,
        "bars": int(len(enriched)),
        "funnel": summarize_funnel(records),
        "strategy_errors": errors,
    }


# --------------------------------------------------------------------------------------
# Report assembly
# --------------------------------------------------------------------------------------
def _stage_table(
    enriched_by_symbol: Dict[str, pd.DataFrame],
    entries: Sequence[Entry],
    config: ExitConfig,
) -> Dict[str, Any]:
    """Counterfactual expectancy of the trades each chain stage blocked.

    Each stage's rejects are simulated as their own book, so a blocked trade can never
    block a delivered trade and the ``DELIVERED`` row equals the headline sample.
    """
    groups: Dict[str, List[Entry]] = defaultdict(list)
    for e in entries:
        groups[e.blocked_stage or "DELIVERED"].append(e)
    rows = {
        stage: segment_metrics(simulate_all(enriched_by_symbol, items, config))
        for stage, items in groups.items()
    }
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]["trades"]))


def _cost_sensitivity(
    enriched_by_symbol: Dict[str, pd.DataFrame], entries: Sequence[Entry], base: ExitConfig
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for scale in (0.0, 0.5, 1.0, 1.5, 2.0):
        cfg = ExitConfig(**{**base.__dict__, "name": f"cost_x{scale}", "cost_scale": scale})
        m = segment_metrics(simulate_all(enriched_by_symbol, entries, cfg))
        out[f"x{scale}"] = {
            "expectancy_pct": m["expectancy_pct"],
            "win_rate_pct": m["win_rate_pct"],
            "profit_factor": m["profit_factor"],
            "trades": m["trades"],
        }
    return out


def build_experiments(base_horizon: str) -> List[ExitConfig]:
    """Single-change experiments. Each one alters exactly one assumption."""
    base = ExitConfig(name="base", max_holding_bars=HOLD_BARS[base_horizon], target_pct=TARGET_PCT[base_horizon])
    exps = [
        base,
        ExitConfig(name="plan_levels", target_mode="plan", max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="plan_levels_hold_15", target_mode="plan", max_holding_bars=15),
        ExitConfig(name="plan_stop_trail_2.5xATR", target_mode="none", trail_atr_mult=2.5, max_holding_bars=20),
        ExitConfig(name="target_1.0R", target_mode="r", target_r=1.0, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="target_1.5R", target_mode="r", target_r=1.5, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="target_2.0R", target_mode="r", target_r=2.0, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="target_2.5R", target_mode="r", target_r=2.5, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="target_3.0R", target_mode="r", target_r=3.0, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="stop_1.2xATR", atr_stop_mult=1.2, max_holding_bars=HOLD_BARS[base_horizon], target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="stop_2.4xATR", atr_stop_mult=2.4, max_holding_bars=HOLD_BARS[base_horizon], target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="stop_3.0xATR", atr_stop_mult=3.0, max_holding_bars=HOLD_BARS[base_horizon], target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="hold_5", max_holding_bars=5, target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="hold_10", max_holding_bars=10, target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="hold_15", max_holding_bars=15, target_pct=TARGET_PCT[base_horizon]),
        ExitConfig(name="trail_2.5xATR", target_mode="none", trail_atr_mult=2.5, max_holding_bars=20),
        ExitConfig(name="trail_1.5xATR", target_mode="none", trail_atr_mult=1.5, max_holding_bars=20),
        ExitConfig(name="be_at_1R_target_2R", target_mode="r", target_r=2.0, break_even_at_r=1.0, max_holding_bars=HOLD_BARS[base_horizon]),
        ExitConfig(name="trail_1.5xATR_target_3R", target_mode="r", target_r=3.0, trail_atr_mult=1.5, trail_after_r=1.0, max_holding_bars=20),
    ]
    return exps


def main() -> int:
    ap = argparse.ArgumentParser(description="Edge-discovery diagnostics")
    ap.add_argument("--start", default=BASELINE_START)
    ap.add_argument("--end", default=BASELINE_END)
    ap.add_argument("--json", default="docs/edge_discovery_metrics.json")
    ap.add_argument("--symbols", default="", help="comma separated subset (default: baseline universe)")
    ap.add_argument("--baseline-json", default="docs/baseline_metrics.json")
    ap.add_argument("--cache", default="", help="write the collected entries and ML audit here")
    ap.add_argument("--reuse", default="", help="load a previous cache instead of refitting/replaying")
    ap.add_argument(
        "--ml-splits",
        type=int,
        default=ML_SPLITS,
        help=f"out-of-fold splits per symbol/horizon (default {ML_SPLITS}; 2 leaves a third unscored)",
    )
    args = ap.parse_args()

    universe = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()) or BASELINE_UNIVERSE
    print(f"Edge discovery | {args.start} -> {args.end} | {len(universe)} symbols")
    datasets = _fetch(universe, args.start, args.end)
    if not datasets:
        print("FATAL: no usable data fetched.")
        return 2

    bench_df, bench_source = _benchmark(datasets, args.start, args.end)
    bench_enriched = TechnicalAnalysisEngine().compute_dataframe(bench_df)
    print(f"Benchmark: {bench_source} ({len(bench_df)} bars)")

    registry = StrategyRegistry()
    enriched_by_symbol: Dict[str, pd.DataFrame] = {}
    all_entries: List[Entry] = []
    run_meta: List[Dict[str, Any]] = []
    ml_audit: Dict[str, Any] = {}
    drift: Dict[str, Any] = {}

    if args.reuse and Path(args.reuse).exists():
        cached = json.loads(Path(args.reuse).read_text(encoding="utf-8"))
        try:
            verify_cache_snapshot_hash(cached, datasets)
        except ValueError as exc:
            print(f"FATAL: {exc}")
            return 2
        all_entries = [Entry(**e) for e in cached["entries"]]
        run_meta = cached.get("runs", [])
        ml_audit = cached.get("ml", {})
        drift = cached.get("drift", {})
        for sym, df in datasets.items():
            enriched_by_symbol[sym] = TechnicalAnalysisEngine().compute_dataframe(df)
        print(f"Reused {len(all_entries)} cached candidates from {args.reuse}")
    else:
        for horizon in BASELINE_HORIZONS:
            for sym, df in datasets.items():
                enriched = TechnicalAnalysisEngine().compute_dataframe(df)
                enriched_by_symbol[sym] = enriched
                probs, base_rates, _labels, meta = _ml_fit(enriched, ml_splits=args.ml_splits)
                ml_audit[sym] = meta
                if meta.get("top_features"):
                    drift[sym] = _drift(enriched, list(meta["top_features"].keys()))
                entries, info = collect_entries(
                    sym, enriched, _weekly(df), registry, horizon, bench_enriched, (probs, base_rates)
                )
                info["ml"] = meta
                run_meta.append(info)
                all_entries.extend(entries)
                print(
                    f"  {sym:10s} {horizon:11s} candidates={len(entries):5d} "
                    f"delivered={sum(1 for e in entries if e.action in ('BUY', 'SELL')):4d}"
                )
        if args.cache:
            write_cache(
                args.cache,
                {
                    "schema_version": 2,
                    "ohlcv_snapshot_hash": compute_ohlcv_snapshot_hash(datasets),
                    "entries": [asdict(e) for e in all_entries],
                    "runs": run_meta,
                    "ml": ml_audit,
                    "drift": drift,
                },
            )

    if not all_entries:
        print("FATAL: no candidates.")
        return 2

    base_cfg = ExitConfig(name="base")
    delivered = [e for e in all_entries if e.action in ("BUY", "SELL")]
    blocked = [e for e in all_entries if e.action not in ("BUY", "SELL")]

    # --- simulator vs engine consistency check on the base configuration -----------------
    engine_trades = 0
    engine_exp: List[float] = []
    backtester = BacktestingEngine()
    by_run: Dict[Tuple[str, str], List[Entry]] = defaultdict(list)
    for e in delivered:
        by_run[(e.symbol, e.horizon)].append(e)
    for (sym, horizon), items in by_run.items():
        sig = pd.Series(0, index=enriched_by_symbol[sym].index, dtype=int)
        for e in items:
            sig.iloc[e.signal_idx] = 1 if e.side == "BUY" else -1
        sim = backtester.run_signal_series_backtest(
            enriched=enriched_by_symbol[sym], signals=sig, strategy_name=f"{sym}_{horizon}",
            initial_capital=INITIAL_CAPITAL, target_return_pct=TARGET_PCT[horizon],
            atr_stop_mult=ATR_STOP_MULT, max_holding_bars=HOLD_BARS[horizon], horizon=horizon,
        )
        engine_trades += len(sim["trades"])
        engine_exp.extend([t.return_pct for t in sim["trades"]])

    base_trades = simulate_all(enriched_by_symbol, delivered, base_cfg)
    candidate_base = simulate_all(enriched_by_symbol, all_entries, base_cfg)
    base_metrics = segment_metrics(base_trades)
    consistency = {
        "engine_trades": engine_trades,
        "simulator_trades": len(base_trades),
        "trade_count_match": engine_trades == len(base_trades),
        "engine_expectancy_pct": round(float(np.mean(engine_exp)), 3) if engine_exp else 0.0,
        "simulator_expectancy_pct": base_metrics["expectancy_pct"],
        "note": "Simulator mirrors the engine; a mismatch means the comparison is not like-for-like.",
    }

    # --- experiments on delivered signals ------------------------------------------------
    experiments: Dict[str, Any] = {}
    for cfg in build_experiments("short_term"):
        trades = simulate_all(enriched_by_symbol, delivered, cfg)
        m = segment_metrics(trades)
        experiments[cfg.name] = {
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "expectancy_pct": m["expectancy_pct"],
            "expectancy_ci95_pct": m["expectancy_ci95_pct"],
            "profit_factor": m["profit_factor"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "avg_mfe_pct": m["avg_mfe_pct"],
            "avg_mae_pct": m["avg_mae_pct"],
            "avg_holding_bars": m["avg_holding_bars"],
            "significant": m["significant"],
        }
    # candidate population gives the same experiments far more statistical power
    candidate_experiments: Dict[str, Any] = {}
    for cfg in build_experiments("short_term"):
        trades = simulate_all(enriched_by_symbol, all_entries, cfg)
        m = segment_metrics(trades)
        candidate_experiments[cfg.name] = {
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "expectancy_pct": m["expectancy_pct"],
            "expectancy_ci95_pct": m["expectancy_ci95_pct"],
            "profit_factor": m["profit_factor"],
            "avg_mfe_pct": m["avg_mfe_pct"],
            "avg_mae_pct": m["avg_mae_pct"],
        }

    # --- segments ------------------------------------------------------------------------
    atr_cut = tercile([t.atr_pct for t in base_trades])
    hold_cut = tercile([float(t.holding_bars) for t in base_trades])
    ml_cut = tercile([t.ml_prob for t in base_trades if t.ml_prob is not None])
    fold = fold_labels([e.signal_date for e in all_entries])

    segments = {
        "side": _group(base_trades, lambda t: t.side),
        "symbol": _group(base_trades, lambda t: t.symbol),
        "strategy": _group(base_trades, lambda t: t.strategy),
        "regime": _group(base_trades, lambda t: t.regime),
        "trend_state": _group(base_trades, lambda t: t.trend_state),
        "entry_type": _group(base_trades, lambda t: t.entry_type),
        "horizon": _group(base_trades, lambda t: t.horizon),
        "weekday": _group(base_trades, lambda t: t.weekday),
        "volatility_bucket": _group(base_trades, lambda t: atr_cut(t.atr_pct)),
        "holding_bucket": _group(base_trades, lambda t: hold_cut(float(t.holding_bars))),
        "exit_reason": _group(base_trades, lambda t: t.exit_reason),
        "ml_bucket": _group(base_trades, lambda t: ml_cut(t.ml_prob) if t.ml_prob is not None else "UNKNOWN"),
        "fold": _group(base_trades, lambda t: fold(t.signal_date)),
        "planned_rr_bucket": _group(base_trades, lambda t: "R<1" if t.planned_rr < 1.0 else ("R1-2" if t.planned_rr < 2.0 else "R>=2")),
        "blocked_stage": _stage_table(enriched_by_symbol, all_entries, base_cfg),
    }

    # --- walk forward --------------------------------------------------------------------
    all_dates = [e.signal_date for e in all_entries]
    date_fold = fold_labels(all_dates)
    walk_forward: Dict[str, Any] = {}
    for name, pool in (("arbitrated", base_trades), ("candidate", candidate_base)):
        folds: Dict[str, Any] = {}
        for k in range(1, FOLDS + 1):
            key = f"F{k}"
            items = [t for t in pool if date_fold(t.signal_date) == key]
            date_span = [t.signal_date for t in items]
            folds[key] = segment_metrics(items)
            folds[key]["window"] = [min(date_span), max(date_span)] if date_span else ["", ""]
        walk_forward[name] = folds

    # Every experiment must also be judged fold by fold: a config that only works in one
    # period is a curve fit, not an edge.
    experiment_folds: Dict[str, Any] = {}
    for cfg in build_experiments("short_term"):
        trades = simulate_all(enriched_by_symbol, delivered, cfg)
        experiment_folds[cfg.name] = {
            f"F{k}": segment_metrics([t for t in trades if date_fold(t.signal_date) == f"F{k}"])
            for k in range(1, FOLDS + 1)
        }

    # --- cost sensitivity -----------------------------------------------------------------
    cost_sens = {
        "arbitrated": _cost_sensitivity(enriched_by_symbol, delivered, base_cfg),
        "candidate": _cost_sensitivity(enriched_by_symbol, all_entries, base_cfg),
    }

    # --- loss anatomy ---------------------------------------------------------------------
    losers = [t for t in base_trades if t.return_pct <= 0]
    winners = [t for t in base_trades if t.return_pct > 0]
    target_pct_of_stop = float(np.mean([t.stop_distance_pct for t in base_trades])) if base_trades else 0.0
    loss_anatomy = {
        "losers": len(losers),
        "winners": len(winners),
        "losers_exit_reasons": dict(Counter(t.exit_reason for t in losers).most_common()),
        "winners_exit_reasons": dict(Counter(t.exit_reason for t in winners).most_common()),
        "losers_avg_mae_pct": round(float(np.mean([t.mae_pct for t in losers])), 3) if losers else 0.0,
        "losers_avg_mfe_pct": round(float(np.mean([t.mfe_pct for t in losers])), 3) if losers else 0.0,
        "losers_with_mfe_ge_1pct_pct": round(float(np.mean([t.mfe_pct >= 1.0 for t in losers])) * 100.0, 2) if losers else 0.0,
        "losers_with_mfe_ge_target_pct": round(
            float(np.mean([t.mfe_pct >= TARGET_PCT["short_term"] * 100.0 for t in losers])) * 100.0, 2
        ) if losers else 0.0,
        "winners_avg_mae_pct": round(float(np.mean([t.mae_pct for t in winners])), 3) if winners else 0.0,
        "avg_stop_distance_pct": round(target_pct_of_stop, 3),
        "avg_planned_rr": round(float(np.mean([t.planned_rr for t in base_trades])), 3) if base_trades else 0.0,
        "payoff_ratio": base_metrics["payoff_ratio"],
        "breakeven_win_rate_at_payoff_pct": round(
            100.0 / (1.0 + base_metrics["payoff_ratio"]), 2
        ) if base_metrics["payoff_ratio"] > 0 else 0.0,
        "avg_cost_bps": base_metrics["avg_cost_bps"],
        "cost_share_of_avg_win_pct": round(
            base_metrics["avg_cost_bps"] / 100.0 / base_metrics["avg_win_pct"] * 100.0, 2
        ) if base_metrics["avg_win_pct"] else 0.0,
    }

    # --- strategy ranking (independent per-strategy runs from the Phase-0 baseline) --------
    strategy_ranking: Dict[str, Any] = {}
    baseline_path = Path(args.baseline_json)
    if not baseline_path.is_absolute():
        baseline_path = (BACKEND_ROOT / baseline_path) if (BACKEND_ROOT / baseline_path).exists() else (BACKEND_ROOT.parent / baseline_path)
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        strategy_ranking = baseline.get("per_strategy", {})
    except Exception as exc:
        strategy_ranking = {"error": f"{type(exc).__name__}: {exc}"}

    pooled_ml = _pool_ml(ml_audit)
    total_candidates = len(all_entries)
    total_delivered = len(delivered)

    result: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": {"start": args.start, "end": args.end},
        "universe": list(datasets.keys()),
        "benchmark": bench_source,
        "config": {
            "horizons": list(BASELINE_HORIZONS),
            "execution": "next bar open",
            "costs": "indian statutory + spread/slippage/impact (DELIVERY)",
            "base": {
                "atr_stop_mult": ATR_STOP_MULT,
                "target_pct": TARGET_PCT,
                "hold_bars": HOLD_BARS,
                "initial_capital": INITIAL_CAPITAL,
            },
            "ml_splits": int(args.ml_splits),
            "min_segment_trades": MIN_SEGMENT_TRADES,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "folds": FOLDS,
        },
        "signal_frequency": {
            "candidates": total_candidates,
            "delivered": total_delivered,
            "delivery_rate_pct": round(total_delivered / total_candidates * 100.0, 2) if total_candidates else 0.0,
        },
        "simulator_vs_engine": consistency,
        "baseline": {
            "arbitrated": base_metrics,
            "candidate": segment_metrics(candidate_base),
        },
        "loss_anatomy": loss_anatomy,
        "segments": segments,
        "experiments": {"arbitrated": experiments, "candidate": candidate_experiments},
        "walk_forward": walk_forward,
        "experiment_folds": experiment_folds,
        "cost_sensitivity": cost_sens,
        "ml": {"per_symbol": ml_audit, "pooled": pooled_ml, "feature_drift_psi": drift},
        "strategy_ranking_source": str(baseline_path),
        "strategy_ranking": strategy_ranking,
        "runs": run_meta,
        "limitations": [
            "Daily bars only: weekday is measurable, intraday session timing is not.",
            "One candidate per bar when several strategies fire (first in registry order), because "
            "per-bar selection_score is computed only inside SignalService.",
            "The trigger gate is the documented causal breakout/pullback mirror, not the full "
            "six-gate EntryQualityEvaluator.",
            "Confidence is constant, so hysteresis only exercises cooldown/min-hold clocks.",
            "Position sizing is per (symbol, horizon) sleeve with 1% risk and a 20% notional cap; "
            "portfolio-level correlation limits are not modelled.",
            "Segments under 30 trades are reported but must not be used for conclusions.",
            "Universe is 12 large caps that survived to today: mild survivorship bias remains.",
        ],
    }

    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_path}")
    print(
        json.dumps(
            {
                "simulator_vs_engine": consistency,
                "arbitrated": {k: base_metrics[k] for k in ("trades", "win_rate_pct", "expectancy_pct", "profit_factor")},
                "loss_anatomy": loss_anatomy,
                "top_experiments": {
                    k: v["expectancy_pct"]
                    for k, v in sorted(experiments.items(), key=lambda kv: kv[1]["expectancy_pct"], reverse=True)[:5]
                },
            },
            indent=2,
        )
    )
    return 0


def _pool_ml(per_symbol: Dict[str, Any]) -> Dict[str, Any]:
    """Sample-weighted pool of per-symbol ML audit numbers."""
    ok = [v for v in per_symbol.values() if isinstance(v, dict) and v.get("n_oos")]
    if not ok:
        return {}
    total = sum(int(v["n_oos"]) for v in ok)
    weighted = lambda key: round(sum(float(v[key]) * int(v["n_oos"]) for v in ok) / total, 4)  # noqa: E731
    return {
        "n_oos": total,
        "symbols": len(ok),
        "base_rate": round(float(np.mean([v["base_rate"] for v in ok])), 4),
        "brier": weighted("brier"),
        "brier_skill_vs_base_rate": weighted("brier_skill_vs_base_rate"),
        "log_loss": weighted("log_loss"),
        "roc_auc": weighted("roc_auc"),
        "pr_auc": weighted("pr_auc"),
        "accuracy": weighted("accuracy"),
        "precision": weighted("precision"),
        "recall": weighted("recall"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
