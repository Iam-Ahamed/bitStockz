"""Phase-2 edge validation: verify, diagnose, ablate and stress-test the Phase-1 findings.

``edge_discovery.py`` measured *what* the book earns.  This harness answers the Phase-2
questions:

  1. reproducibility - does the cached candidate set replay to the same book, and where does
     the engine differ from the simulator (trade by trade, component by component)?
  2. why the raw pool loses - segments the candidate book by every dimension the Phase-1
     harness did not record (sector, liquidity, extension, consensus, R:R, stop width) and
     tests failure patterns such as late entries, wide stops and HTF conflict;
  3. strategy quality - standalone attribution, exact duplicate detection, agreement
     correlation and whether "more agreeing strategies" adds information;
  4. ML quality - label balance, calibration, regime-conditional AUC, feature-group ablation
     and a shuffled-label leakage control;
  5. arbitration - per-gate counterfactuals, the fold with no delivered trades, and what
     happens to candidates whose ML probability was never computed;
  6. exits - the same experiments re-scored on disjoint development / validation / test
     periods, with a reality check that accounts for the number of configurations tried.

Everything is measurement.  No production behaviour is changed here.

Usage:
    ./.venv/Scripts/python.exe scripts/phase2_validation.py \
        --reuse /tmp/edge_cache_full.json --json ../docs/phase2_metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (BACKEND_ROOT, BACKEND_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.core.config import get_settings  # noqa: E402
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig  # noqa: E402
from app.engines.backtesting.engine import BacktestingEngine  # noqa: E402
from app.engines.ml.features import FEATURE_COLUMNS, FeatureEngineer  # noqa: E402
from app.engines.ml.models_tabular import TabularModelSuite  # noqa: E402
from app.engines.strategies.base import StrategyContext  # noqa: E402
from app.engines.strategies.registry import StrategyRegistry  # noqa: E402
from app.engines.technical.indicators import TechnicalAnalysisEngine  # noqa: E402

from baseline_metrics import (  # noqa: E402
    ATR_STOP_MULT,
    BASELINE_HORIZONS,
    HOLD_BARS,
    INITIAL_CAPITAL,
    TARGET_PCT,
    _fetch,
)
from edge_discovery import (  # noqa: E402
    FOLDS,
    Entry,
    ExitConfig,
    _group,
    bootstrap_ci,
    build_experiments,
    fold_labels,
    segment_metrics,
    simulate_all,
    tercile,
)

MIN_N = 30
DRAWS = 1000
SEED = 11
REALITY_DRAWS = 800

# Sector map for the fixed baseline universe.  Daily bars carry no sector column, so the
# label is static metadata, not a point-in-time feature.
SECTORS: Dict[str, str] = {
    "RELIANCE": "Energy",
    "TCS": "IT",
    "INFY": "IT",
    "HDFCBANK": "Financials",
    "ICICIBANK": "Financials",
    "SBIN": "Financials",
    "LT": "Industrials",
    "ITC": "FMCG",
    "BHARTIARTL": "Telecom",
    "AXISBANK": "Financials",
    "KOTAKBANK": "Financials",
    "MARUTI": "Auto",
}

# Feature groups used by the ablation study.
FABRICATED = ["india_vix_level", "market_breadth_pct", "sector_momentum_pct"]
CAUSAL_SMC = [c for c in FEATURE_COLUMNS if c.startswith("causal_")]
MOMENTUM = ["ret_1", "ret_3", "ret_5", "ret_10", "ret_20", "ema_9_20_spread", "ema_20_50_spread", "ema_50_200_spread"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _f(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _pct(part: int, whole: int) -> float:
    return round(part / whole * 100.0, 2) if whole else 0.0


def _stats(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) < 2:
        return {"n": int(len(arr)), "mean": round(float(arr.mean()), 3) if len(arr) else 0.0, "t": 0.0}
    sd = float(arr.std(ddof=1))
    t = float(arr.mean() / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    return {"n": int(len(arr)), "mean": round(float(arr.mean()), 3), "t": round(t, 2)}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = a != 0, b != 0
    union = int((fa | fb).sum())
    return round(float((fa & fb).sum() / union), 3) if union else 1.0


# --------------------------------------------------------------------------------------
# Task 1 - reproducibility and engine reconciliation
# --------------------------------------------------------------------------------------
def _signal_series_for(df: pd.DataFrame, entries: Sequence[Entry]) -> pd.Series:
    sig = pd.Series(0, index=df.index, dtype=int)
    for e in entries:
        if 0 <= e.signal_idx < len(sig):
            sig.iloc[e.signal_idx] = 1 if e.side == "BUY" else -1
    return sig


def engine_reconciliation(
    enriched_by_symbol: Dict[str, pd.DataFrame],
    delivered: Sequence[Entry],
    stored: Dict[str, Any],
) -> Dict[str, Any]:
    """Price-by-price comparison of the engine and the simulator on the base config."""
    base = ExitConfig(name="base")
    sim_trades = simulate_all(enriched_by_symbol, delivered, base)
    backtester = BacktestingEngine()
    by_run: Dict[Tuple[str, str], List[Entry]] = defaultdict(list)
    for e in delivered:
        by_run[(e.symbol, e.horizon)].append(e)

    matched = 0
    entry_diff: List[float] = []
    exit_diff: List[float] = []
    qty_diff: List[int] = []
    pnl_diff: List[float] = []
    engine_exp: List[float] = []
    unmatched = 0
    attribute_missing = False

    for (sym, horizon), items in by_run.items():
        df = enriched_by_symbol[sym]
        sim = [
            t for t in simulate_all({sym: df}, items, base)
        ]
        try:
            res = backtester.run_signal_series_backtest(
                enriched=df,
                signals=_signal_series_for(df, items),
                strategy_name=f"{sym}_{horizon}",
                initial_capital=INITIAL_CAPITAL,
                target_return_pct=TARGET_PCT[horizon],
                atr_stop_mult=ATR_STOP_MULT,
                max_holding_bars=HOLD_BARS[horizon],
                horizon=horizon,
            )
        except Exception as exc:  # pragma: no cover - diagnostic only
            return {"error": f"{type(exc).__name__}: {exc}"}
        trades = res.get("trades", [])
        engine_exp.extend([float(getattr(t, "return_pct", 0.0)) for t in trades])
        by_entry = {}
        for t in trades:
            key = str(getattr(t, "entry_time", getattr(t, "entry_date", "")))
            by_entry.setdefault(key, []).append(t)
        for t in sim:
            cands = by_entry.get(str(t.entry_time))
            if not cands:
                unmatched += 1
                continue
            et = cands.pop(0)
            ep, xp = getattr(et, "entry_price", None), getattr(et, "exit_price", None)
            q = getattr(et, "quantity", None)
            if ep is None or xp is None or q is None:
                attribute_missing = True
                continue
            matched += 1
            entry_diff.append(abs(float(ep) - t.entry_price))
            exit_diff.append(abs(float(xp) - t.exit_price))
            qty_diff.append(abs(int(q) - t.quantity))
            pnl_diff.append(abs(float(getattr(et, "pnl", 0.0)) - t.pnl))

    sim_metrics = segment_metrics(sim_trades)
    engine_mean = round(float(np.mean(engine_exp)), 3) if engine_exp else 0.0
    # Rounding counterfactual: the engine rounds each trade return to 2 dp, the simulator to 3.
    two_dp = round(float(np.mean([round(t.return_pct, 2) for t in sim_trades])), 3) if sim_trades else 0.0
    three_dp = sim_metrics["expectancy_pct"]
    prior = ((stored.get("baseline") or {}).get("arbitrated") or {}) if stored else {}
    return {
        "engine_trades": len(engine_exp),
        "simulator_trades": len(sim_trades),
        "trade_count_match": len(engine_exp) == len(sim_trades),
        "engine_expectancy_pct": engine_mean,
        "simulator_expectancy_pct": three_dp,
        "expectancy_gap_pct": round(engine_mean - three_dp, 4),
        "rounding_effect_pct": round(two_dp - three_dp, 4),
        "gap_explained_by_rounding_pct": round(
            abs((engine_mean - three_dp) - (two_dp - three_dp)), 4
        ) if engine_mean else 0.0,
        "trades_matched_on_entry_time": matched,
        "trades_unmatched": unmatched,
        "engine_trade_attributes_missing": attribute_missing,
        "max_abs_entry_price_diff": round(max(entry_diff), 4) if entry_diff else 0.0,
        "max_abs_exit_price_diff": round(max(exit_diff), 4) if exit_diff else 0.0,
        "max_abs_quantity_diff": max(qty_diff) if qty_diff else 0,
        "max_abs_pnl_diff": round(max(pnl_diff), 2) if pnl_diff else 0.0,
        "reproduced_phase1_expectancy_pct": prior.get("expectancy_pct"),
        "reproduced_phase1_trades": prior.get("trades"),
        "reproduced_within_rounding": bool(
            prior and abs(three_dp - float(prior.get("expectancy_pct", 0.0))) <= 0.01
            and len(sim_trades) == int(prior.get("trades", 0))
        ),
    }


def cost_recompute(
    enriched_by_symbol: Dict[str, pd.DataFrame],
    delivered: Sequence[Entry],
    trades: Sequence[Any],
) -> Dict[str, Any]:
    """Recompute each trade's costs from the published cost model and compare with the book."""
    calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    by_key = {(t.symbol, t.signal_idx): t for t in trades}
    mismatches = 0
    checked = 0
    gross = 0.0
    costs = 0.0
    for e in delivered:
        t = by_key.get((e.symbol, e.signal_idx))
        df = enriched_by_symbol.get(e.symbol)
        if t is None or df is None:
            continue
        i0 = e.entry_idx
        if i0 >= len(df):
            continue
        turnover = float((df["close"] * df["volume"]).rolling(20, min_periods=1).mean().iloc[i0 - 1])
        leg_in = calc.calculate_leg(
            side=t.side, gross_price=t.entry_price, quantity=t.quantity,
            avg_bar_turnover_inr=turnover, is_opening=True, mode="DELIVERY",
        )
        exit_side = "SELL" if t.side == "BUY" else "BUY"
        leg_out = calc.calculate_leg(
            side=exit_side, gross_price=t.exit_price, quantity=t.quantity,
            avg_bar_turnover_inr=turnover, is_opening=False, mode="DELIVERY",
        )
        total = leg_in.total_cost_inr + leg_out.total_cost_inr
        checked += 1
        if abs(total - t.execution_cost_inr) > 0.5:
            mismatches += 1
        gross += (t.exit_price - t.entry_price) * t.quantity * (1 if t.side == "BUY" else -1)
        costs += t.execution_cost_inr
    return {
        "trades_checked": checked,
        "cost_mismatches": mismatches,
        "gross_pnl_inr": round(gross, 2),
        "total_costs_inr": round(costs, 2),
        "net_pnl_inr": round(gross - costs, 2),
        "cost_share_of_gross_win_pct": round(costs / gross * 100.0, 2) if gross > 0 else 0.0,
    }


def independent_observations(trades: Sequence[Any]) -> Dict[str, Any]:
    """Effective sample size from overlap of open positions, plus raw counts."""
    concurrent: Dict[Tuple[str, int], int] = defaultdict(int)
    for t in trades:
        start = max(0, t.signal_idx + 1)
        for k in range(start, start + max(1, t.holding_bars)):
            concurrent[(t.symbol, k)] += 1
    weights = [
        float(np.mean([1.0 / concurrent[(t.symbol, k)] for k in range(max(0, t.signal_idx + 1), max(0, t.signal_idx + 1) + max(1, t.holding_bars))]))
        for t in trades
    ]
    return {
        "trades": len(trades),
        "symbols": len({t.symbol for t in trades}),
        "distinct_days": len({t.signal_date for t in trades}),
        "avg_concurrency": round(float(np.mean(list(concurrent.values()))), 2) if concurrent else 0.0,
        "effective_n_independent": round(float(sum(weights)), 1) if weights else 0.0,
        "avg_uniqueness": round(float(np.mean(weights)), 3) if weights else 0.0,
    }


# --------------------------------------------------------------------------------------
# Market context attached to each cached candidate
# --------------------------------------------------------------------------------------
@dataclass
class Context:
    sector: str
    turnover_cr: float
    rel_volume: float
    rsi: float
    adx: float
    dist_ema20_pct: float
    dist_20h_pct: float
    realized_vol: float
    consensus: int
    gap_pct: float


def build_context(
    entries: Sequence[Entry],
    enriched_by_symbol: Dict[str, pd.DataFrame],
    series_by_run: Dict[Tuple[str, str], Dict[str, pd.Series]],
) -> Dict[Tuple[str, int], Context]:
    out: Dict[Tuple[str, int], Context] = {}
    for e in entries:
        df = enriched_by_symbol.get(e.symbol)
        if df is None or not (0 <= e.signal_idx < len(df)):
            continue
        row = df.iloc[e.signal_idx]
        close = _f(row.get("close"), 0.0) or 0.0
        if close <= 0:
            continue
        turnover = _f((row.get("close", 0) * row.get("volume", 0)), 0.0) or 0.0
        # 20-bar turnover average, matching the liquidity screen the arbiter sees.
        lo = max(0, e.signal_idx - 19)
        window = df.iloc[lo : e.signal_idx + 1]
        avg_turnover = float((window["close"] * window["volume"]).mean()) if len(window) else turnover
        prior_high = _f(df["high"].iloc[lo : e.signal_idx].max() if e.signal_idx > lo else None, close) or close
        ema20 = _f(row.get("ema_20"), close) or close
        rets = df["close"].pct_change().iloc[lo : e.signal_idx + 1]
        vol = float(rets.std(ddof=1) * math.sqrt(252) * 100.0) if len(rets) > 3 else 0.0
        entry_open = _f(df["open"].iloc[e.entry_idx], close) if e.entry_idx < len(df) else close
        sign = 1.0 if e.side == "BUY" else -1.0
        same = 0
        for name, s in (series_by_run.get((e.symbol, e.horizon)) or {}).items():
            if 0 <= e.signal_idx < len(s) and np.sign(int(s.iloc[e.signal_idx])) == np.sign(int(sign)):
                same += 1
        out[(e.symbol, e.signal_idx)] = Context(
            sector=SECTORS.get(e.symbol, "Other"),
            turnover_cr=round(avg_turnover / 1e7, 1),
            rel_volume=round(_f(row.get("relative_volume"), 1.0) or 1.0, 2),
            rsi=round(_f(row.get("rsi_14"), 50.0) or 50.0, 1),
            adx=round(_f(row.get("adx_14"), 0.0) or 0.0, 1),
            dist_ema20_pct=round((close / ema20 - 1.0) * 100.0 * sign, 2),
            dist_20h_pct=round((close / prior_high - 1.0) * 100.0 * sign, 2),
            realized_vol=round(vol, 2),
            consensus=same,
            gap_pct=round((entry_open / close - 1.0) * 100.0 * sign, 3),
        )
    return out


def strategy_series(
    enriched_by_symbol: Dict[str, pd.DataFrame], registry: StrategyRegistry
) -> Tuple[Dict[Tuple[str, str], Dict[str, pd.Series]], Dict[str, str]]:
    out: Dict[Tuple[str, str], Dict[str, pd.Series]] = {}
    errors: Dict[str, str] = {}
    for sym, df in enriched_by_symbol.items():
        for horizon in BASELINE_HORIZONS:
            ctx = StrategyContext(
                symbol=sym, timeframe="1d", enriched_df=df, technical={},
                price_action={}, smc={}, ict={}, horizon=horizon,
            )
            per: Dict[str, pd.Series] = {}
            for strat in registry.list_strategies(horizon=horizon):
                try:
                    per[strat.strategy_name] = pd.Series(
                        strat.signal_series(ctx), index=df.index
                    ).fillna(0).astype(int)
                except Exception as exc:  # pragma: no cover
                    errors[strat.strategy_name] = f"{type(exc).__name__}: {exc}"
            out[(sym, horizon)] = per
    return out, errors


# --------------------------------------------------------------------------------------
# Task 2 - failure patterns
# --------------------------------------------------------------------------------------
def failure_patterns(
    trades: Sequence[Any],
    ctx: Dict[Tuple[str, int], Context],
    htf_bias: Optional[Dict[Tuple[str, int], str]] = None,
) -> Dict[str, Any]:
    def c(t: Any) -> Optional[Context]:
        return ctx.get((t.symbol, t.signal_idx))

    def h(t: Any) -> Optional[str]:
        raw = (htf_bias or {}).get((t.symbol, getattr(t, "horizon", None), t.signal_idx))
        label = str(raw or "").upper()
        return label if label in ("BULLISH", "BEARISH") else None

    predicates: Dict[str, Callable[[Any], Optional[bool]]] = {
        "late_entry_gap_up_over_0.5pct": lambda t: (c(t).gap_pct > 0.5) if c(t) else None,
        "extended_from_ema20_over_2pct": lambda t: (c(t).dist_ema20_pct > 2.0) if c(t) else None,
        "breakout_over_20bar_high_over_3pct": lambda t: (c(t).dist_20h_pct > 3.0) if c(t) else None,
        "wide_stop_over_3.5pct": lambda t: t.stop_distance_pct > 3.5,
        "tight_stop_under_1.5pct": lambda t: t.stop_distance_pct < 1.5,
        "planned_rr_under_1.5": lambda t: t.planned_rr < 1.5,
        "htf_conflict": lambda t: (
            (t.side == "BUY" and h(t) == "BEARISH") or (t.side == "SELL" and h(t) == "BULLISH")
        ) if h(t) is not None else None,
        "choppy_regime": lambda t: t.regime in {"SIDEWAYS_MARKET", "LOW_VOLATILITY_MARKET"},
        "low_adx_under_20": lambda t: (c(t).adx < 20.0) if c(t) else None,
        "high_adx_over_30": lambda t: (c(t).adx > 30.0) if c(t) else None,
        "thin_liquidity_under_20cr": lambda t: (c(t).turnover_cr < 20.0) if c(t) else None,
        "volume_surge_over_2x": lambda t: (c(t).rel_volume > 2.0) if c(t) else None,
        "low_volume_under_0.7x": lambda t: (c(t).rel_volume < 0.7) if c(t) else None,
        "never_in_profit": lambda t: t.mfe_pct <= 0.0,
        "no_consensus": lambda t: (c(t).consensus <= 1) if c(t) else None,
    }
    rows: Dict[str, Any] = {}
    for name, pred in predicates.items():
        hit = [t for t in trades if pred(t) is True]
        miss = [t for t in trades if pred(t) is False]
        if not hit:
            continue
        hm, mm = segment_metrics(hit), segment_metrics(miss)
        rows[name] = {
            "trades": hm["trades"],
            "share_of_book_pct": _pct(hm["trades"], len(trades)),
            "win_rate_pct": hm["win_rate_pct"],
            "expectancy_pct": hm["expectancy_pct"],
            "expectancy_ci95_pct": hm["expectancy_ci95_pct"],
            "rest_expectancy_pct": mm["expectancy_pct"],
            "edge_vs_rest_pct": round(hm["expectancy_pct"] - mm["expectancy_pct"], 3),
        }
    return dict(sorted(rows.items(), key=lambda kv: kv[1]["expectancy_pct"]))


def with_htf(entries: Sequence[Entry]) -> Dict[Tuple[str, str, int], str]:
    """Map (symbol, horizon, signal_idx) to the MTF bias.

    Bias is computed per horizon, so the horizon is part of the key: a short-term and a general
    entry can share a ``signal_idx`` (same daily bar) but must not share a bias.
    """
    return {(e.symbol, e.horizon, e.signal_idx): e.htf_bias for e in entries}


# --------------------------------------------------------------------------------------
# Task 3 - strategy quality
# --------------------------------------------------------------------------------------
def strategy_audit(
    trades: Sequence[Any],
    series_by_run: Dict[Tuple[str, str], Dict[str, pd.Series]],
    date_fold: Callable[[str], str],
) -> Dict[str, Any]:
    per: Dict[str, Any] = {}
    by_strategy: Dict[str, List[Any]] = defaultdict(list)
    for t in trades:
        by_strategy[t.strategy].append(t)
    for name, items in by_strategy.items():
        m = segment_metrics(items)
        folds = {f"F{k}": segment_metrics([t for t in items if date_fold(t.signal_date) == f"F{k}"]) for k in (1, 2, 3)}
        per[name] = {
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "expectancy_pct": m["expectancy_pct"],
            "expectancy_ci95_pct": m["expectancy_ci95_pct"],
            "profit_factor": m["profit_factor"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "avg_r_multiple": round(float(np.mean([t.r_multiple for t in items])), 3),
            "folds": {k: {"trades": v["trades"], "expectancy_pct": v["expectancy_pct"]} for k, v in folds.items()},
            "regimes": {
                k: {"trades": v["trades"], "expectancy_pct": v["expectancy_pct"]}
                for k, v in _group(items, lambda t: t.regime, limit=8).items()
            },
            "insufficient_sample": m["trades"] < MIN_N,
            "positive_folds": sum(1 for v in folds.values() if v["trades"] >= 10 and v["expectancy_pct"] > 0),
        }

    # Exact duplicate detection on the raw signal arrays (not on trades).
    dup_pairs: List[Dict[str, Any]] = []
    names = sorted({n for per_run in series_by_run.values() for n in per_run})
    pooled: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    for (sym, horizon), per_run in series_by_run.items():
        for n, s in per_run.items():
            pooled[(sym, horizon)].append(np.asarray(s.to_numpy(), dtype=int))
    del names
    for i, a in enumerate(sorted({n for r in series_by_run.values() for n in r})):
        for b in sorted({n for r in series_by_run.values() for n in r})[i + 1 :]:
            identical = 0
            compared = 0
            jac: List[float] = []
            for (sym, horizon), per_run in series_by_run.items():
                if a not in per_run or b not in per_run:
                    continue
                va = per_run[a].to_numpy(dtype=int)
                vb = per_run[b].to_numpy(dtype=int)
                compared += 1
                identical += int(np.array_equal(va, vb))
                jac.append(jaccard(va, vb))
            if compared and identical == compared:
                dup_pairs.append({"a": a, "b": b, "runs": compared, "relation": "identical_signal_series"})
            elif jac and float(np.mean(jac)) >= 0.6:
                dup_pairs.append(
                    {"a": a, "b": b, "runs": compared, "relation": "high_overlap", "mean_jaccard": round(float(np.mean(jac)), 3)}
                )

    # Consensus vs independence: does adding agreeing strategies add information?
    consensus: Dict[str, Any] = {}
    for label, lo, hi in (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4+", 4, 99)):
        sel = [t for t in trades if lo <= t.consensus <= hi] if hasattr(trades[0] if trades else None, "consensus") else []
        if sel:
            consensus[label] = segment_metrics(sel)
    return {
        "per_strategy": dict(sorted(per.items(), key=lambda kv: -kv[1]["trades"])),
        "duplicates": dup_pairs,
        "consensus": consensus,
        "strategies_measured": len(per),
    }


# --------------------------------------------------------------------------------------
# Task 4 - ML diagnostics
# --------------------------------------------------------------------------------------
def _pool_oof(evals: Dict[str, Any], n: int) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Mean of the per-model out-of-fold probabilities, on the rows both models scored."""
    acc = np.zeros(n, dtype=float)
    count = np.zeros(n, dtype=float)
    mask = np.zeros(n, dtype=bool)
    importances: List[np.ndarray] = []
    for _name, ev in evals.items():
        m = np.asarray(getattr(ev, "oof_mask", []), dtype=bool)
        if m.size != n or m.sum() < 20:
            continue
        raw = getattr(ev, "oof_calibrated_probs", None)
        p = np.asarray(raw if raw is not None and np.size(raw) else ev.oof_probs, dtype=float)
        if p.size != n:
            continue
        acc[m] += np.clip(p[m], 0.01, 0.99)
        count[m] += 1.0
        mask |= m
        model = getattr(ev, "fitted_model", None)
        imp = getattr(model, "feature_importances_", None) if model is not None else None
        if imp is not None:
            importances.append(np.asarray(imp, dtype=float))
    probs = np.where(count > 0, acc / np.maximum(count, 1.0), np.nan)
    return probs, mask, importances


def _score(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    base = float(np.mean(y))
    brier = float(np.mean((p - y) ** 2))
    ref = float(np.mean((base - y) ** 2))
    try:
        auc = float(roc_auc_score(y, p))
        pr = float(average_precision_score(y, p))
        ll = float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9), labels=[0, 1]))
    except Exception:
        auc = pr = ll = 0.0
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "n": int(len(y)),
        "base_rate": round(base, 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr, 4),
        "brier": round(brier, 4),
        "brier_skill_vs_base_rate": round(1.0 - brier / max(ref, 1e-9), 4),
        "log_loss": round(ll, 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
    }


def ml_probe(enriched: pd.DataFrame, symbols: Sequence[str]) -> Dict[str, Any]:
    """Feature-group ablation, shuffled-label control and calibration on a symbol subset."""
    fe = FeatureEngineer()
    suite = TabularModelSuite()
    rng = np.random.default_rng(SEED)
    variants: Dict[str, List[str]] = {
        "full": list(FEATURE_COLUMNS),
        "drop_fabricated": [c for c in FEATURE_COLUMNS if c not in FABRICATED],
        "drop_causal_smc": [c for c in FEATURE_COLUMNS if c not in CAUSAL_SMC],
        "drop_momentum": [c for c in FEATURE_COLUMNS if c not in MOMENTUM],
        "drop_regime": [c for c in FEATURE_COLUMNS if c != "regime_code"],
    }
    out: Dict[str, Any] = {"symbols": list(symbols), "variants": {}, "labels": {}, "calibration": {}, "regime_auc": {}}
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    all_reg: List[np.ndarray] = []
    for sym in symbols:
        df = enriched.get(sym)
        if df is None:
            continue
        try:
            X, _y_dir, y_t1, y_fwd, _ = fe.prepare_supervised_dataset(df, "short_term")
        except Exception as exc:
            out.setdefault("errors", {})[sym] = f"{type(exc).__name__}: {exc}"
            continue
        if len(X) < 150 or y_t1.nunique() < 2:
            out.setdefault("errors", {})[sym] = f"n={len(X)} classes={int(y_t1.nunique())}"
            continue
        # Label audit
        y_arr = y_t1.to_numpy(dtype=int)
        fwd_arr = y_fwd.to_numpy(dtype=float)
        out["labels"][sym] = {
            "n": int(len(y_arr)),
            "positive_rate": round(float(y_arr.mean()), 4),
            "mean_fwd_ret_positive_pct": round(float(fwd_arr[y_arr == 1].mean()), 3) if (y_arr == 1).any() else 0.0,
            "mean_fwd_ret_negative_pct": round(float(fwd_arr[y_arr == 0].mean()), 3) if (y_arr == 0).any() else 0.0,
            "horizon_bars": FeatureEngineer.horizon_forward_bars("short_term"),
            "label_overlap_bars": int(FeatureEngineer.horizon_forward_bars("short_term")),
        }
        for name, cols in variants.items():
            cols = [c for c in cols if c in X.columns]
            try:
                evals = suite.fit_and_evaluate(X[cols], y_t1, X[cols].iloc[[-1]], fast_mode=True)
            except Exception as exc:
                out.setdefault("errors", {})[f"{sym}:{name}"] = f"{type(exc).__name__}: {exc}"
                continue
            probs, mask, imps = _pool_oof(evals, len(X))
            sel = mask & np.isfinite(probs)
            if sel.sum() < 100:
                continue
            s = _score(y_arr[sel], probs[sel])
            prev = out["variants"].setdefault(name, {"pooled_y": [], "pooled_p": [], "per_symbol": {}})
            prev["per_symbol"][sym] = s
            prev["pooled_y"].append(y_arr[sel])
            prev["pooled_p"].append(probs[sel])
            if name == "full":
                all_y.append(y_arr[sel])
                all_p.append(probs[sel])
                reg = X["regime_code"].to_numpy(dtype=float)[sel]
                all_reg.append(reg)
                if imps:
                    mean_imp = np.mean(np.vstack(imps), axis=0)
                    order = np.argsort(mean_imp)[::-1][:8]
                    out.setdefault("importance", {})[sym] = {
                        str(cols[i]): round(float(mean_imp[i]), 4) for i in order
                    }
        # Shuffled-label control on this symbol: a real signal must collapse to chance.
        try:
            shuffled = pd.Series(rng.permutation(y_t1.to_numpy()))
            evals = suite.fit_and_evaluate(X, shuffled, X.iloc[[-1]], fast_mode=True)
            probs, mask, _ = _pool_oof(evals, len(X))
            sel = mask & np.isfinite(probs)
            if sel.sum() >= 100:
                out.setdefault("shuffled_control", {})[sym] = _score(shuffled.to_numpy()[sel], probs[sel])
        except Exception as exc:
            out.setdefault("errors", {})[f"{sym}:shuffled"] = f"{type(exc).__name__}: {exc}"

    for name, block in out["variants"].items():
        ys = np.concatenate(block["pooled_y"]) if block["pooled_y"] else np.array([])
        ps = np.concatenate(block["pooled_p"]) if block["pooled_p"] else np.array([])
        if len(ys):
            block["pooled"] = _score(ys, ps)
            del block["pooled_y"], block["pooled_p"]

    if all_y:
        y = np.concatenate(all_y)
        p = np.concatenate(all_p)
        reg = np.concatenate(all_reg)
        edges = np.linspace(0.0, 1.0, 6)
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if sel.sum() >= 20:
                bins.append(
                    {
                        "bin": f"{lo:.1f}-{hi:.1f}",
                        "n": int(sel.sum()),
                        "predicted": round(float(p[sel].mean()), 4),
                        "actual": round(float(y[sel].mean()), 4),
                    }
                )
        out["calibration"] = {"bins": bins, "mean_probability": round(float(p.mean()), 4), "base_rate": round(float(y.mean()), 4)}
        for label, lo, hi in (("bearish", -4.5, -0.5), ("sideways", -0.5, 0.5), ("bullish", 0.5, 4.5)):
            sel = (reg >= lo) & (reg <= hi)
            if sel.sum() >= 100 and len(np.unique(y[sel])) > 1:
                out["regime_auc"][label] = _score(y[sel], p[sel])
    return out


# --------------------------------------------------------------------------------------
# Task 5 - arbitration diagnostics
# --------------------------------------------------------------------------------------
def arbitration(
    entries: Sequence[Entry],
    enriched_by_symbol: Dict[str, pd.DataFrame],
    delivered: Sequence[Entry],
    date_fold: Callable[[str], str],
) -> Dict[str, Any]:
    base = ExitConfig(name="base")
    stages: Dict[str, List[Entry]] = defaultdict(list)
    for e in entries:
        stages[e.blocked_stage or "DELIVERED"].append(e)

    rows: Dict[str, Any] = {}
    for stage, items in stages.items():
        book = simulate_all(enriched_by_symbol, items, base)
        m = segment_metrics(book)
        rows[stage] = {
            "candidates": len(items),
            "simulated_trades": m["trades"],
            "expectancy_pct": m["expectancy_pct"],
            "expectancy_ci95_pct": m["expectancy_ci95_pct"],
            "win_rate_pct": m["win_rate_pct"],
            "profit_factor": m["profit_factor"],
            "share_of_candidates_pct": _pct(len(items), len(entries)),
        }

    delivered_m = segment_metrics(simulate_all(enriched_by_symbol, delivered, base))
    population_m = segment_metrics(simulate_all(enriched_by_symbol, entries, base))
    rows = dict(sorted(rows.items(), key=lambda kv: -kv[1]["candidates"]))
    incremental = {
        stage: round(float(v["expectancy_pct"]) - population_m["expectancy_pct"], 3)
        for stage, v in rows.items()
    }

    # Fold accounting: which fold had no delivered trades, and why?
    folds: Dict[str, Any] = {}
    for k in (1, 2, 3):
        key = f"F{k}"
        pool = [e for e in entries if date_fold(e.signal_date) == key]
        if not pool:
            folds[key] = {"candidates": 0}
            continue
        blocked = Counter(e.blocked_stage or "DELIVERED" for e in pool)
        no_ml = [e for e in pool if e.ml_prob is None]
        folds[key] = {
            "candidates": len(pool),
            "window": [min(e.signal_date for e in pool), max(e.signal_date for e in pool)],
            "delivered": blocked.get("DELIVERED", 0),
            "blocked_by_stage": dict(blocked.most_common()),
            "candidates_without_ml_probability": len(no_ml),
            "share_without_ml_pct": _pct(len(no_ml), len(pool)),
            "ml_veto_blocks_without_probability": sum(
                1 for e in pool if e.blocked_stage == "ML_VETO" and e.ml_prob is None
            ),
        }

    # What the ML_VETO gate would deliver under an explicit missing-prediction policy.
    settings = get_settings()
    min_rr = float(settings.MIN_RISK_REWARD_RATIO)
    strict_rr = min_rr * 1.5
    no_prob_blocked = [e for e in entries if e.blocked_stage == "ML_VETO" and e.ml_prob is None]
    strict_pass = [e for e in no_prob_blocked if e.planned_rr >= strict_rr]
    missing_ml_policy = {
        "candidates_blocked_at_ml_veto_without_probability": len(no_prob_blocked),
        "share_of_all_candidates_pct": _pct(len(no_prob_blocked), len(entries)),
        "veto_policy_expectancy_pct": segment_metrics(simulate_all(enriched_by_symbol, no_prob_blocked, base))["expectancy_pct"],
        "strict_rr_policy_rule": f"pass only when planned R:R >= {strict_rr:.2f} (1.5x the {min_rr:.2f} minimum)",
        "strict_rr_candidates": len(strict_pass),
        "strict_rr_expectancy_pct": segment_metrics(simulate_all(enriched_by_symbol, strict_pass, base))["expectancy_pct"]
        if strict_pass
        else 0.0,
        "expected_trades_added_pct_of_book": _pct(
            segment_metrics(simulate_all(enriched_by_symbol, strict_pass, base))["trades"] if strict_pass else 0,
            delivered_m["trades"] or 1,
        ),
    }

    return {
        "stages": rows,
        "stage_incremental_value_pct": incremental,
        "population": population_m,
        "delivered": delivered_m,
        "gate_lift_pct": round(delivered_m["expectancy_pct"] - population_m["expectancy_pct"], 3),
        "folds": folds,
        "missing_ml_policy": missing_ml_policy,
        "first_blocker_counts": dict(Counter(e.blocked_stage or "DELIVERED" for e in entries).most_common()),
    }


# --------------------------------------------------------------------------------------
# Task 6 - exits on disjoint dev / validation / test periods
# --------------------------------------------------------------------------------------
def split_thirds(dates: Sequence[str]) -> Callable[[str], str]:
    stamps = sorted(pd.to_datetime(pd.Series(list(dates))).unique())
    if len(stamps) < 9:
        return lambda _d: "DEV"
    lo = pd.Timestamp(stamps[int(len(stamps) / 3)])
    hi = pd.Timestamp(stamps[int(2 * len(stamps) / 3)])

    def label(date_str: str) -> str:
        ts = pd.Timestamp(date_str)
        if ts <= lo:
            return "DEV"
        if ts <= hi:
            return "VALID"
        return "TEST"

    return label


def reality_check(
    trades_by_config: Dict[str, Sequence[Any]],
    draws: int = REALITY_DRAWS,
    seed: int = SEED,
) -> Dict[str, Any]:
    """White-style reality check over entry-level bootstrap samples of every configuration.

    Each configuration is re-scored on the same resampled *entries*, which keeps the
    cross-configuration correlation that makes naive per-config p-values too optimistic.
    """
    entry_returns: Dict[str, Dict[Tuple[str, int], float]] = {}
    for name, trades in trades_by_config.items():
        entry_returns[name] = {(t.symbol, t.signal_idx): t.return_pct for t in trades}
    keys = sorted({k for book in entry_returns.values() for k in book})
    if not keys:
        return {}
    observed = {name: round(float(np.mean(list(book.values()))), 3) for name, book in entry_returns.items() if book}
    rng = np.random.default_rng(seed)
    key_idx = {k: i for i, k in enumerate(keys)}
    matrix = {name: np.full(len(keys), np.nan) for name in entry_returns}
    for name, book in entry_returns.items():
        for k, v in book.items():
            matrix[name][key_idx[k]] = v
    best_obs = max(observed.values()) if observed else 0.0
    null_max: List[float] = []
    for _ in range(draws):
        sample = rng.integers(0, len(keys), size=len(keys))
        maxima = []
        for name, arr in matrix.items():
            vals = arr[sample]
            vals = vals[np.isfinite(vals)]
            if len(vals) < 10:
                continue
            maxima.append(float(np.mean(vals)) - observed[name])
        if maxima:
            null_max.append(max(maxima))
    p = float(np.mean(np.asarray(null_max) >= best_obs)) if null_max else 1.0
    return {
        "configurations": len(observed),
        "best_configuration": max(observed, key=observed.get) if observed else None,
        "best_observed_expectancy_pct": best_obs,
        "reality_check_p_value": round(p, 4),
        "bootstrap_draws": draws,
        "note": "p = share of centred bootstrap maxima at least as large as the best observed edge.",
    }


def exit_experiments(
    enriched_by_symbol: Dict[str, pd.DataFrame],
    delivered: Sequence[Entry],
    all_entries: Sequence[Entry],
) -> Dict[str, Any]:
    configs = build_experiments("short_term")
    split = split_thirds([t.signal_date for t in simulate_all(enriched_by_symbol, delivered, configs[0])])
    windows: Dict[str, List[str]] = {}
    per_config: Dict[str, Any] = {}
    trades_by_config: Dict[str, Sequence[Any]] = {}
    base_trades = simulate_all(enriched_by_symbol, delivered, configs[0])
    for t in base_trades:
        windows.setdefault(split(t.signal_date), []).append(t.signal_date)
    window_span = {k: [min(v), max(v)] for k, v in windows.items()}

    for cfg in configs:
        trades = simulate_all(enriched_by_symbol, delivered, cfg)
        trades_by_config[cfg.name] = trades
        m = segment_metrics(trades)
        parts = {
            part: segment_metrics([t for t in trades if split(t.signal_date) == part])
            for part in ("DEV", "VALID", "TEST")
        }
        per_config[cfg.name] = {
            "trades": m["trades"],
            "expectancy_pct": m["expectancy_pct"],
            "expectancy_ci95_pct": m["expectancy_ci95_pct"],
            "win_rate_pct": m["win_rate_pct"],
            "profit_factor": m["profit_factor"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "avg_holding_bars": m["avg_holding_bars"],
            "splits": {
                part: {
                    "trades": v["trades"],
                    "expectancy_pct": v["expectancy_pct"],
                    "expectancy_ci95_pct": v["expectancy_ci95_pct"],
                }
                for part, v in parts.items()
            },
            "survives_all_splits": all(
                v["trades"] >= 15 and v["expectancy_pct"] > 0 for v in parts.values()
            ),
        }

    # Selection protocol: pick on DEV, report VALID and TEST untouched.
    dev_ranked = sorted(
        ((name, v["splits"]["DEV"]["expectancy_pct"]) for name, v in per_config.items() if v["splits"]["DEV"]["trades"] >= 15),
        key=lambda kv: kv[1],
        reverse=True,
    )
    selection = {}
    if dev_ranked:
        chosen = dev_ranked[0][0]
        selection = {
            "selected_on_dev": chosen,
            "dev_expectancy_pct": dev_ranked[0][1],
            "validation_expectancy_pct": per_config[chosen]["splits"]["VALID"]["expectancy_pct"],
            "test_expectancy_pct": per_config[chosen]["splits"]["TEST"]["expectancy_pct"],
            "candidates_ranked_on_dev": len(dev_ranked),
            "test_set_used_for_selection": False,
        }

    reality = reality_check(trades_by_config)
    candidate_reality = reality_check(
        {cfg.name: simulate_all(enriched_by_symbol, all_entries, cfg) for cfg in configs}
    )
    return {
        "configurations": len(configs),
        "windows": window_span,
        "selection_protocol": selection,
        "results": per_config,
        "reality_check_delivered": reality,
        "reality_check_candidates": candidate_reality,
        "bonferroni_alpha": round(0.05 / max(len(configs), 1), 5),
        "bonferroni_t_threshold": round(
            float(NormalDist().inv_cdf(1.0 - (0.05 / max(len(configs), 1)) / 2.0)), 2
        ),
    }


# --------------------------------------------------------------------------------------
# Task 7 - experiment registry
# --------------------------------------------------------------------------------------
def register_experiments(
    experiments: Dict[str, Any],
    window: Dict[str, str],
    splits: Dict[str, List[str]],
    base_name: str = "base",
    population: str = "DELIVERED",
) -> Dict[str, Any]:
    base = experiments.get(base_name, {})
    rows: List[Dict[str, Any]] = []
    for i, (name, m) in enumerate(experiments.items(), start=1):
        delta = round(float(m.get("expectancy_pct", 0.0)) - float(base.get("expectancy_pct", 0.0)), 3)
        ci = m.get("expectancy_ci95_pct", [0.0, 0.0])
        rows.append(
            {
                "experiment_id": f"P2-EXIT-{i:02d}",
                "name": name,
                "hypothesis": "Changing this exit assumption changes net expectancy after costs.",
                "baseline_configuration": base_name,
                "changed_variable": name,
                "population": population,
                "dataset": {"window": window, "splits": splits},
                "trades": m.get("trades", 0),
                "expectancy_pct": m.get("expectancy_pct", 0.0),
                "expectancy_ci95_pct": ci,
                "delta_vs_baseline_pct": delta,
                "profit_factor": m.get("profit_factor", 0.0),
                "max_drawdown_pct": m.get("max_drawdown_pct", 0.0),
                "excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
                "conclusion": (
                    "improves"
                    if delta > 0 and ci[0] > 0
                    else "worse"
                    if delta < 0 and ci[1] < 0
                    else "inconclusive"
                ),
                "reproducibility": {
                    "script": "backend/scripts/phase2_validation.py",
                    "cached_candidates": "/tmp/edge_cache_full.json",
                    "engine": "edge_discovery.simulate_all (parity-checked against BacktestingEngine)",
                    "seed": SEED,
                },
            }
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "one changed variable per experiment; selection on DEV only; VALID/TEST untouched",
        "experiments": rows,
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Phase-2 edge validation")
    ap.add_argument("--reuse", default="data/edge_cache_c2.json")
    ap.add_argument("--json", default="../docs/phase2_metrics.json")
    ap.add_argument("--registry", default="../docs/experiment_registry.json")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--ml-symbols", default="RELIANCE,TCS,HDFCBANK")
    args = ap.parse_args()

    cache = Path(args.reuse)
    if not cache.exists():
        print(f"FATAL: cache not found: {cache}")
        return 2
    cached = json.loads(cache.read_text(encoding="utf-8"))
    entries = [Entry(**e) for e in cached["entries"]]
    print(f"Loaded {len(entries)} cached candidates")

    universe = tuple(sorted({e.symbol for e in entries}))
    datasets = _fetch(universe, args.start, args.end)
    from edge_discovery import verify_cache_snapshot_hash

    try:
        verify_cache_snapshot_hash(cached, datasets)
    except ValueError as exc:
        print(f"FATAL: {exc}")
        return 2
    enriched: Dict[str, pd.DataFrame] = {
        sym: TechnicalAnalysisEngine().compute_dataframe(df) for sym, df in datasets.items()
    }
    print(f"Refetched and enriched {len(enriched)} symbols")

    registry = StrategyRegistry()
    series_by_run, series_errors = strategy_series(enriched, registry)
    ctx = build_context(entries, enriched, series_by_run)
    print(f"Built market context for {len(ctx)} candidates")

    delivered = [e for e in entries if e.action in ("BUY", "SELL")]
    htf_map = with_htf(entries)
    date_fold = fold_labels([e.signal_date for e in entries], FOLDS)
    base_cfg = ExitConfig(name="base")
    base_trades = simulate_all(enriched, delivered, base_cfg)
    candidate_trades = simulate_all(enriched, entries, base_cfg)

    # Attach consensus to trades (segment_metrics works on DiagTrade, so mirror it).
    consensus_map = {k: v.consensus for k, v in ctx.items()}
    for t in base_trades + candidate_trades:
        object.__setattr__(t, "consensus", consensus_map.get((t.symbol, t.signal_idx), 0))

    exit_doc = exit_experiments(enriched, delivered, entries)

    stored_path = Path(args.json).parent / "edge_discovery_metrics.json"
    stored: Dict[str, Any] = {}
    if stored_path.exists():
        try:
            stored = json.loads(stored_path.read_text(encoding="utf-8"))
        except Exception:
            stored = {}

    result: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": {"start": args.start, "end": args.end},
        "universe": list(universe),
        "candidates": len(entries),
        "delivered": len(delivered),
        "task1_reproducibility": {
            "engine_vs_simulator": engine_reconciliation(enriched, delivered, stored),
            "cost_recompute": cost_recompute(enriched, delivered, base_trades),
            "independent_observations": independent_observations(base_trades),
            "cached_entries_used": str(cache),
            "ml_ensemble_deterministic": False,
        },
        "task2_segments": {
            "symbol": _group(candidate_trades, lambda t: t.symbol),
            "ml_prob": _group(candidate_trades, _ml_prob_bucket(candidate_trades)),
            "htf_confirmation": _group(candidate_trades, lambda t: _htf_confirmation_bucket(htf_map, t)),
            "sector": _group(candidate_trades, lambda t: ctx[(t.symbol, t.signal_idx)].sector if (t.symbol, t.signal_idx) in ctx else "Unknown"),
            "liquidity": _group(candidate_trades, lambda t: _liquidity_bucket(ctx, t)),
            "relative_volume": _group(candidate_trades, lambda t: _relvol_bucket(ctx, t)),
            "rsi": _group(candidate_trades, lambda t: _tercile_bucket(ctx, t, "rsi", 30, 55)),
            "adx": _group(candidate_trades, lambda t: _tercile_bucket(ctx, t, "adx", 20, 30)),
            "extension_from_ema20": _group(candidate_trades, lambda t: _extension_bucket(ctx, t)),
            "consensus": _group(candidate_trades, lambda t: _consensus_bucket(ctx, t)),
            "gap_at_entry": _group(candidate_trades, lambda t: "GAP_UP" if (ctx.get((t.symbol, t.signal_idx)) and ctx[(t.symbol, t.signal_idx)].gap_pct > 0.25) else "NO_GAP"),
            "stop_width": _group(candidate_trades, lambda t: "NARROW" if t.stop_distance_pct < 2.0 else ("MID" if t.stop_distance_pct < 3.5 else "WIDE")),
            "planned_rr": _group(candidate_trades, lambda t: "R<1.5" if t.planned_rr < 1.5 else ("R1.5-2.5" if t.planned_rr < 2.5 else "R>=2.5")),
            "trend_vs_side": _group(candidate_trades, lambda t: f"{t.trend_state}/{'LONG' if t.side == 'BUY' else 'SHORT'}"),
            "entry_type": _group(candidate_trades, lambda t: t.entry_type),
            "regime": _group(candidate_trades, lambda t: t.regime),
            "atr_pct": _group(candidate_trades, lambda t: tercile([x.atr_pct for x in candidate_trades])(t.atr_pct)),
            "hold_bars": _group(candidate_trades, lambda t: "1-2" if t.holding_bars <= 2 else ("3-5" if t.holding_bars <= 5 else "6+")),
            "weekday": _group(candidate_trades, lambda t: t.weekday),
            "delivered_only": {
                "sector": _group(base_trades, lambda t: ctx[(t.symbol, t.signal_idx)].sector if (t.symbol, t.signal_idx) in ctx else "Unknown"),
                "consensus": _group(base_trades, lambda t: _consensus_bucket(ctx, t)),
                "liquidity": _group(base_trades, lambda t: _liquidity_bucket(ctx, t)),
            },
        },
        "task2_failure_patterns": failure_patterns(candidate_trades, ctx, htf_map),
        "task3_strategy": strategy_audit(candidate_trades, series_by_run, date_fold),
        "task3_strategy_errors": series_errors,
        "task4_ml": {
            "phase1_pooled": ((stored.get("ml") or {}).get("pooled") or {}),
            "phase1_drift_psi": ((stored.get("ml") or {}).get("feature_drift_psi") or {}),
            "probe": ml_probe(enriched, [s.strip().upper() for s in args.ml_symbols.split(",") if s.strip()]),
        },
        "task5_arbitration": arbitration(entries, enriched, delivered, date_fold),
        "task6_exits": exit_doc,
        "limitations": [
            "Daily bars only; intraday timing and session effects are not measurable.",
            "One candidate per firing bar, first in registry order.",
            "Position sizing is per (symbol, horizon) sleeve at 1% risk, 20% notional cap.",
            "The 12-symbol universe is today's large caps: survivorship bias remains.",
            "ML ensembles are not bit-reproducible; counts can vary by a few trades between runs.",
            "Cached candidates come from one Phase-1 run; totals therefore match that run, not a fresh refit.",
        ],
    }

    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out_path}")

    registry_doc = register_experiments(
        exit_doc["results"],
        {"start": args.start, "end": args.end},
        exit_doc["windows"],
    )
    reg_path = Path(args.registry)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(json.dumps(registry_doc, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {reg_path}")

    print(
        json.dumps(
            {
                "engine_vs_simulator": result["task1_reproducibility"]["engine_vs_simulator"],
                "independent_observations": result["task1_reproducibility"]["independent_observations"],
                "gate_lift_pct": result["task5_arbitration"]["gate_lift_pct"],
                "missing_ml_policy": result["task5_arbitration"]["missing_ml_policy"],
                "reality_check_delivered": result["task6_exits"]["reality_check_delivered"],
                "selection": result["task6_exits"]["selection_protocol"],
            },
            indent=2,
        )
    )
    return 0


def _split_windows(enriched, delivered, date_fold) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    for e in delivered:
        out[date_fold(e.signal_date)].append(e.signal_date)
    return out


def _liquidity_bucket(ctx: Dict[Tuple[str, int], Context], t: Any) -> str:
    c = ctx.get((t.symbol, t.signal_idx))
    if c is None:
        return "Unknown"
    return "<20cr" if c.turnover_cr < 20 else ("20-50cr" if c.turnover_cr < 50 else ("50-200cr" if c.turnover_cr < 200 else ">=200cr"))


def _relvol_bucket(ctx: Dict[Tuple[str, int], Context], t: Any) -> str:
    c = ctx.get((t.symbol, t.signal_idx))
    if c is None:
        return "Unknown"
    return "<0.7" if c.rel_volume < 0.7 else ("0.7-1.3" if c.rel_volume < 1.3 else ("1.3-2.0" if c.rel_volume < 2.0 else ">=2.0"))


def _tercile_bucket(ctx: Dict[Tuple[str, int], Context], t: Any, field: str, lo: float, hi: float) -> str:
    c = ctx.get((t.symbol, t.signal_idx))
    if c is None:
        return "Unknown"
    v = getattr(c, field)
    return f"<{lo}" if v < lo else (f"{lo}-{hi}" if v < hi else f">={hi}")


def _extension_bucket(ctx: Dict[Tuple[str, int], Context], t: Any) -> str:
    c = ctx.get((t.symbol, t.signal_idx))
    if c is None:
        return "Unknown"
    v = c.dist_ema20_pct
    return "<0" if v < 0 else ("0-1" if v < 1 else ("1-2" if v < 2 else ">=2"))


def _consensus_bucket(ctx: Dict[Tuple[str, int], Context], t: Any) -> str:
    c = ctx.get((t.symbol, t.signal_idx))
    if c is None:
        return "Unknown"
    return str(c.consensus) if c.consensus < 4 else "4+"


def _htf_confirmation_bucket(htf_bias: Dict[Tuple[str, str, int], str], t: Any) -> str:
    """Was the higher-timeframe bias aligned with, opposite to, or silent on the trade side?

    ``NEUTRAL`` means the MTF engine had no directional bias (or no value at all); it is
    deliberately not folded into either ALIGNED or CONFLICT, because absence of evidence is
    not evidence of conflict.
    """
    label = str(
        (htf_bias or {}).get((t.symbol, getattr(t, "horizon", None), t.signal_idx)) or ""
    ).upper()
    if label not in ("BULLISH", "BEARISH"):
        return "NEUTRAL"
    aligned = (t.side == "BUY" and label == "BULLISH") or (t.side == "SELL" and label == "BEARISH")
    return "ALIGNED" if aligned else "CONFLICT"


def _ml_prob_bucket(trades: Sequence[Any]) -> Callable[[Any], str]:
    """Tercile the (out-of-fold only) ML probability; ``None`` stays a distinct bucket.

    Candidates whose probability was never computed must not be silently dropped or mapped to
    a low-confidence bucket -- that is the Phase-1 mistake the brief calls out.
    """
    cut = tercile([t.ml_prob for t in trades if getattr(t, "ml_prob", None) is not None])
    return lambda t: "UNKNOWN" if getattr(t, "ml_prob", None) is None else cut(float(t.ml_prob))


if __name__ == "__main__":
    raise SystemExit(main())
