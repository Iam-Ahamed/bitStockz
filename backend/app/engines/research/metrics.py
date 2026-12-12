"""Deterministic metric aggregation and acceptance scoring for research experiments.

All numbers here are computed from actual :class:`SimulatedTrade` objects produced by
the causal backtesting engine.  Nothing is estimated by an LLM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from app.engines.backtesting.acceptance import (
    StrategyAcceptanceEvaluator,
    StrategyAcceptanceThresholds,
)
from app.engines.backtesting.engine import SimulatedTrade
from app.engines.backtesting.walkforward_report import WalkForwardComparisonRunner


def _equity_drawdown(trades: List[SimulatedTrade], initial_capital: float) -> tuple[float, float, float]:
    """Return (total_return_pct, max_drawdown_pct, sharpe) from a trade PnL sequence."""
    if not trades:
        return 0.0, 0.0, 0.0
    ordered = sorted(trades, key=lambda t: t.exit_time)
    pnls = np.asarray([float(t.pnl) for t in ordered], dtype=float)
    equity = initial_capital + np.cumsum(pnls)
    eq_full = np.insert(equity, 0, float(initial_capital))
    peak = np.maximum.accumulate(eq_full)
    dd = ((peak - eq_full) / np.where(peak > 0, peak, 1.0)) * 100.0
    max_dd = float(np.max(dd)) if len(dd) else 0.0
    total_ret = float(((eq_full[-1] / max(initial_capital, 1.0)) - 1.0) * 100.0)
    ret_series = np.diff(eq_full) / np.where(eq_full[:-1] > 0, eq_full[:-1], 1.0)
    sharpe = 0.0
    sortino = 0.0
    if len(ret_series) > 2 and np.std(ret_series, ddof=1) > 0:
        sharpe = float((np.mean(ret_series) / np.std(ret_series, ddof=1)) * np.sqrt(252.0))
    downside = ret_series[ret_series < 0]
    if len(downside) > 2 and np.std(downside, ddof=1) > 0:
        sortino = float((np.mean(ret_series) / np.std(downside, ddof=1)) * np.sqrt(252.0))
    return round(total_ret, 2), round(max_dd, 2), round(sharpe, 2), round(sortino, 2)


def summarize_trade_set(
    trades: List[SimulatedTrade],
    bars_evaluated: int = 0,
    initial_capital: float = 1_000_000.0,
) -> Dict[str, Any]:
    """Canonical metrics block from a list of simulated trades."""
    if not trades:
        return {
            "trades": 0,
            "bars_evaluated": int(bars_evaluated),
            "win_rate_pct": 0.0,
            "net_return_pct": 0.0,
            "expectancy_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "target_before_stop_pct": 0.0,
            "stop_before_target_pct": 0.0,
            "signal_frequency_per_100_bars": 0.0,
            "avg_holding_bars": 0.0,
            "avg_cost_bps": 0.0,
            "deflated_sharpe": 0.0,
            "gap_through_stop_count": 0,
        }

    wins = [t for t in trades if t.pnl > 0]
    losses = [abs(t.pnl) for t in trades if t.pnl < 0]
    win_rets = [t.return_pct for t in wins]
    loss_rets = [abs(t.return_pct) for t in trades if t.pnl < 0]
    p_w = len(wins) / len(trades)
    avg_w = float(np.mean(win_rets)) if win_rets else 0.0
    avg_l = float(np.mean(loss_rets)) if loss_rets else 0.0
    expectancy = p_w * avg_w - (1.0 - p_w) * avg_l
    pf = (sum(t.pnl for t in wins) / sum(losses)) if losses else (99.99 if wins else 0.0)
    total_ret, max_dd, sharpe, sortino = _equity_drawdown(trades, initial_capital)
    calmar = round(total_ret / max_dd, 2) if max_dd > 0 else 0.0

    target_hits = sum(1 for t in trades if t.exit_reason == "TARGET_HIT")
    stop_hits = sum(1 for t in trades if t.exit_reason in ("STOP_LOSS", "GAP_THROUGH_STOP"))
    notional = sum(max(t.entry_price * t.quantity, 1.0) for t in trades)
    total_cost = sum(float(t.execution_cost_inr) for t in trades)
    avg_cost_bps = (total_cost / max(notional, 1.0)) * 10_000.0

    return {
        "trades": len(trades),
        "bars_evaluated": int(bars_evaluated),
        "win_rate_pct": round(p_w * 100.0, 2),
        "net_return_pct": total_ret,
        "expectancy_pct": round(expectancy, 2),
        "profit_factor": round(float(min(pf, 99.99)), 2),
        "max_drawdown_pct": max_dd,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "avg_win_pct": round(avg_w, 2),
        "avg_loss_pct": round(avg_l, 2),
        "target_before_stop_pct": round(target_hits / len(trades) * 100.0, 2),
        "stop_before_target_pct": round(stop_hits / len(trades) * 100.0, 2),
        "signal_frequency_per_100_bars": round(len(trades) / max(bars_evaluated, 1) * 100.0, 2),
        "avg_holding_bars": round(float(np.mean([t.holding_bars for t in trades])), 2),
        "avg_cost_bps": round(avg_cost_bps, 2),
        "deflated_sharpe": WalkForwardComparisonRunner._deflated_sharpe(
            sharpe, len(trades), bars_evaluated=max(bars_evaluated, 250), n_trials=50
        ),
        "gap_through_stop_count": sum(1 for t in trades if t.gap_through_stop),
    }


def objective_score(metrics: Dict[str, Any]) -> float:
    """Risk-adjusted selection objective (same spirit as the optimizer)."""
    return float(
        float(metrics.get("expectancy_pct", 0.0)) * 10.0
        + (float(metrics.get("profit_factor", 0.0)) - 1.0) * 5.0
        - float(metrics.get("max_drawdown_pct", 0.0)) * 0.4
    )


def evaluate_acceptance(
    strategy_name: str,
    oos_trades: List[SimulatedTrade],
    oos_metrics: Dict[str, Any],
    regime_performance: List[Dict[str, Any]],
    thresholds: StrategyAcceptanceThresholds,
) -> Dict[str, Any]:
    """Apply the shared acceptance evaluator to out-of-sample results only."""
    report = StrategyAcceptanceEvaluator.evaluate(
        strategy_name=strategy_name,
        trades=oos_trades,
        net_expectancy_pct=float(oos_metrics.get("expectancy_pct", 0.0)),
        oos_return_pct=float(oos_metrics.get("net_return_pct", 0.0)),
        max_drawdown_pct=float(oos_metrics.get("max_drawdown_pct", 0.0)),
        regime_performance=regime_performance,
        profit_factor=float(oos_metrics.get("profit_factor", 0.0)),
        sortino_ratio=float(oos_metrics.get("sortino_ratio", 0.0)),
        calmar_ratio=float(oos_metrics.get("calmar_ratio", 0.0)),
        thresholds=thresholds,
    )
    return report.to_dict()


def oos_promotion_check(
    oos_metrics: Dict[str, Any],
    regime_performance: List[Dict[str, Any]],
    min_trades: int,
    min_expectancy_pct: float,
    min_profit_factor: float,
    max_drawdown_pct: float,
    min_regime_stability: float,
) -> Dict[str, Any]:
    """Predefined, in-sample-independent promotion gate.

    A challenger is eligible for promotion only when *every* rule below passes on
    out-of-sample (walk-forward) results.  In-sample metrics are never consulted.
    """
    failures: List[str] = []
    passes: List[str] = []

    trades = int(oos_metrics.get("trades", 0))
    expectancy = float(oos_metrics.get("expectancy_pct", 0.0))
    pf = float(oos_metrics.get("profit_factor", 0.0))
    max_dd = float(oos_metrics.get("max_drawdown_pct", 0.0))

    if trades >= min_trades:
        passes.append(f"OOS trades {trades} >= {min_trades}")
    else:
        failures.append(f"OOS trades {trades} < {min_trades}")

    if expectancy >= min_expectancy_pct:
        passes.append(f"OOS expectancy {expectancy:+.2f}% >= {min_expectancy_pct:.2f}%")
    else:
        failures.append(f"OOS expectancy {expectancy:+.2f}% < {min_expectancy_pct:.2f}%")

    if pf >= min_profit_factor:
        passes.append(f"OOS profit factor {pf:.2f} >= {min_profit_factor:.2f}")
    else:
        failures.append(f"OOS profit factor {pf:.2f} < {min_profit_factor:.2f}")

    if max_dd <= max_drawdown_pct:
        passes.append(f"OOS max drawdown {max_dd:.2f}% <= {max_drawdown_pct:.2f}%")
    else:
        failures.append(f"OOS max drawdown {max_dd:.2f}% > {max_drawdown_pct:.2f}%")

    active = [r for r in regime_performance if int(r.get("trades", 0)) > 0]
    reg_ratio = (
        sum(1 for r in active if float(r.get("avg_return_pct", 0.0)) >= 0.0) / len(active)
        if active
        else 0.0
    )
    if reg_ratio >= min_regime_stability:
        passes.append(f"OOS regime stability {reg_ratio:.0%} >= {min_regime_stability:.0%}")
    else:
        failures.append(f"OOS regime stability {reg_ratio:.0%} < {min_regime_stability:.0%}")

    return {
        "eligible": len(failures) == 0,
        "passed_rules": passes,
        "failed_rules": failures,
        "regime_stability_ratio": round(reg_ratio, 4),
    }


def expiry_pct(trades: List[SimulatedTrade]) -> float:
    """Share of trades that ended on the time stop rather than a barrier."""
    if not trades:
        return 0.0
    return round(sum(1 for t in trades if t.exit_reason == "TIME_STOP") / len(trades) * 100.0, 2)


def bootstrap_expectancy_ci(
    trades: List[SimulatedTrade], n_sims: int = 500, seed: int = 7
) -> Dict[str, float]:
    """Bootstrap 95% CI of mean net return (percent) to expose weak samples honestly."""
    if len(trades) < 5:
        return {"low_pct": 0.0, "high_pct": 0.0, "mean_pct": 0.0}
    rng = np.random.default_rng(seed)
    rets = np.asarray([t.return_pct for t in trades], dtype=float)
    means = np.array([rng.choice(rets, size=len(rets), replace=True).mean() for _ in range(n_sims)])
    return {
        "low_pct": round(float(np.percentile(means, 2.5)), 3),
        "high_pct": round(float(np.percentile(means, 97.5)), 3),
        "mean_pct": round(float(np.mean(rets)), 3),
    }


def summarize_paper_replay(
    trades: List[SimulatedTrade],
    bars_evaluated: int,
    oos_expectancy_pct: float,
    backtest_cost_bps: float,
) -> Dict[str, Any]:
    """Summarize a *replayed* paper slice (predicted vs actual) honestly.

    The paper slice is a held-out, never-tuned segment executed through the same
    causal engine, then compared with the out-of-sample expectation.  It is not live
    trading; the caller labels it ``PAPER_REPLAY`` so it is never confused with
    production results.
    """
    base = summarize_trade_set(trades, bars_evaluated=bars_evaluated)
    target_before_stop = float(base.get("target_before_stop_pct", 0.0))
    actual_expectancy = float(base.get("expectancy_pct", 0.0))
    # Backtest-vs-paper divergence: how much forward expectation eroded.
    divergence = round(actual_expectancy - float(oos_expectancy_pct), 2)
    cost_drag = round(float(base.get("avg_cost_bps", 0.0)) - float(backtest_cost_bps), 2)
    feasible = int(base.get("trades", 0)) > 0
    return {
        **base,
        "mode": "PAPER_REPLAY",
        "target_before_stop_pct": target_before_stop,
        "backtest_oos_expectancy_pct": round(float(oos_expectancy_pct), 2),
        "expectancy_divergence_pct": divergence,
        "cost_drag_bps": cost_drag,
        "feasible": feasible,
        "sufficient_observations": False,  # filled by caller against thresholds
    }

