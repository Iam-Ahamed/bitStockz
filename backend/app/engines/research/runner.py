"""Deterministic experiment runner for the Research Lab.

Pipeline per hypothesis (bounded):
1. Build causal indicator-enriched frames per symbol.
2. Evaluate every (capped) parameter combination on the chronological **train**
   slice only; select the best by a risk-adjusted objective.
3. Evaluate the selected configuration on the **out-of-sample** slice.
4. Replay the selected configuration on the untouched **paper** slice to measure
   forward execution feasibility and predicted-vs-actual divergence.
5. Run a bounded one-at-a-time feature ablation on the train slice.

Nothing here mutates live trading configuration or places orders.  The LLM analyst
is never consulted for numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from app.core.config import get_settings
from app.engines.backtesting.acceptance import StrategyAcceptanceThresholds
from app.engines.backtesting.costs import ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade
from app.engines.research import RESEARCH_CODE_VERSION
from app.engines.research.catalog import (
    ResearchHypothesis,
    build_signal_series,
    enumerate_param_combos,
    get_hypothesis,
)
from app.engines.research.data import ResearchDataset
from app.engines.research.metrics import (
    bootstrap_expectancy_ci,
    evaluate_acceptance,
    expiry_pct,
    objective_score,
    oos_promotion_check,
    summarize_paper_replay,
    summarize_trade_set,
)
from app.engines.technical.indicators import TechnicalAnalysisEngine

AnalystFn = Callable[[Dict[str, Any]], Dict[str, str]]


@dataclass
class SplitPlan:
    """Chronological bar boundaries for one symbol."""

    train_end: int
    oos_end: int
    total: int

    @property
    def train_bars(self) -> int:
        return self.train_end

    @property
    def oos_bars(self) -> int:
        return max(0, self.oos_end - self.train_end)

    @property
    def paper_bars(self) -> int:
        return max(0, self.total - self.oos_end)


def plan_split(
    total_bars: int,
    train_ratio: float,
    oos_ratio: float,
    min_slice_bars: int = 40,
) -> SplitPlan:
    """Split a bar count into train / OOS / paper boundaries (chronological).

    When history is short, OOS and paper slices are protected up to ``min_slice_bars``
    by borrowing from train (which itself never drops below ``min_slice_bars``).  This
    keeps forward validation meaningful instead of silently starving the OOS slice.
    """
    total = max(0, int(total_bars))
    train_end = int(total * max(0.05, min(0.9, train_ratio)))
    oos_end = train_end + int(total * max(0.0, min(0.9, oos_ratio)))
    oos_end = min(oos_end, total)

    if total >= 3 * min_slice_bars:
        # Ensure OOS and paper each get at least the minimum slice.
        if total - oos_end < min_slice_bars:
            oos_end = total - min_slice_bars
        if oos_end - train_end < min_slice_bars:
            train_end = max(min_slice_bars, oos_end - min_slice_bars)
            oos_end = min(total - min_slice_bars, train_end + min_slice_bars)
            if total - oos_end < min_slice_bars:
                oos_end = total - min_slice_bars
        train_end = max(min_slice_bars, min(train_end, oos_end - min_slice_bars))
    return SplitPlan(train_end=train_end, oos_end=oos_end, total=total)


class ResearchRunner:
    """Runs a single reproducible, bounded research experiment."""

    def __init__(
        self,
        technical_engine: Optional[TechnicalAnalysisEngine] = None,
        analyst: Optional[AnalystFn] = None,
    ) -> None:
        self.settings = get_settings()
        self.technical_engine = technical_engine or TechnicalAnalysisEngine()
        self.engine = BacktestingEngine(technical_engine=self.technical_engine)
        self.analyst = analyst

    # ------------------------------------------------------------------ helpers
    def _enrich(self, dataset: ResearchDataset) -> Dict[str, pd.DataFrame]:
        enriched: Dict[str, pd.DataFrame] = {}
        for sym, df in dataset.frames.items():
            try:
                enriched[sym] = self.technical_engine.compute_dataframe(df.copy())
            except Exception:
                continue
        return enriched

    def _run_slice(
        self,
        enriched: Dict[str, pd.DataFrame],
        signals: Dict[str, pd.Series],
        start: int,
        end: int,
        strategy_name: str,
        horizon: str,
        initial_capital: float,
        target_return_pct: float,
        atr_stop_mult: float,
        max_holding_bars: int,
    ) -> Dict[str, Any]:
        trades: List[SimulatedTrade] = []
        bars = 0
        for sym, frame in enriched.items():
            if end <= start or end - start < 40:
                continue
            sl = frame.iloc[start:end]
            sig = signals[sym].iloc[start:end]
            bars += len(sl)
            sim = self.engine.run_signal_series_backtest(
                enriched=sl,
                signals=sig,
                strategy_name=strategy_name,
                initial_capital=initial_capital,
                target_return_pct=target_return_pct,
                atr_stop_mult=atr_stop_mult,
                max_holding_bars=max_holding_bars,
                horizon=horizon,
            )
            trades.extend(sim.get("trades", []))
        return {"trades": trades, "bars_evaluated": bars}

    @staticmethod
    def _signals_for(
        enriched: Dict[str, pd.DataFrame],
        family: str,
        params: Dict[str, Any],
        toggles: Dict[str, bool],
        horizon: str,
        train_end_by_symbol: Dict[str, int],
    ) -> Dict[str, pd.Series]:
        out: Dict[str, pd.Series] = {}
        for sym, frame in enriched.items():
            out[sym] = build_signal_series(
                family=family,
                enriched=frame,
                params=params,
                toggles=toggles,
                train_end=train_end_by_symbol.get(sym),
                horizon=horizon,
            )
        return out

    def _metrics_for(
        self,
        enriched: Dict[str, pd.DataFrame],
        family: str,
        params: Dict[str, Any],
        toggles: Dict[str, bool],
        horizon: str,
        split_by_symbol: Dict[str, SplitPlan],
        slice_kind: str,
        strategy_name: str,
        initial_capital: float,
        target_return_pct: float,
        atr_stop_mult: float,
        max_holding_bars: int,
    ) -> Dict[str, Any]:
        signals = self._signals_for(
            enriched,
            family,
            params,
            toggles,
            horizon,
            {s: p.train_end for s, p in split_by_symbol.items()},
        )
        trades: List[SimulatedTrade] = []
        bars = 0
        for sym, frame in enriched.items():
            plan = split_by_symbol[sym]
            if slice_kind == "train":
                start, end = 0, plan.train_end
            elif slice_kind == "oos":
                start, end = plan.train_end, plan.oos_end
            else:
                start, end = plan.oos_end, plan.total
            run = self._run_slice(
                {sym: frame},
                {sym: signals[sym]},
                start,
                end,
                strategy_name,
                horizon,
                initial_capital,
                target_return_pct,
                atr_stop_mult,
                max_holding_bars,
            )
            trades.extend(run["trades"])
            bars += run["bars_evaluated"]
        metrics = summarize_trade_set(trades, bars_evaluated=bars, initial_capital=initial_capital)
        metrics["regime_performance"] = BacktestingEngine.summarize_by_regime(trades)
        metrics["expiry_pct"] = expiry_pct(trades)
        metrics["bootstrap_ci"] = bootstrap_expectancy_ci(trades)
        return {"trades": trades, "metrics": metrics, "bars": bars}

    # -------------------------------------------------------------------- main
    def run(
        self,
        hypothesis_id: str,
        dataset: ResearchDataset,
        initial_capital: float = 1_000_000.0,
        cost_config: Optional[ExecutionCostConfig] = None,
        horizon: Optional[str] = None,
    ) -> Dict[str, Any]:
        settings = self.settings
        hypothesis: ResearchHypothesis = get_hypothesis(hypothesis_id)
        horizon = horizon or settings.RESEARCH_CYCLE_HORIZON
        combos = enumerate_param_combos(hypothesis, settings.RESEARCH_MAX_PARAM_COMBOS)
        enriched = self._enrich(dataset)
        if not enriched:
            raise ValueError("Dataset has no usable symbols after validation.")

        split_by_symbol = {
            sym: plan_split(
                len(frame),
                train_ratio=settings.RESEARCH_TRAIN_RATIO,
                oos_ratio=settings.RESEARCH_OOS_RATIO,
            )
            for sym, frame in enriched.items()
        }

        target_return_pct = {
            "scalping": 0.004,
            "intraday": 0.008,
            "short_term": 0.020,
            "swing": 0.045,
        }.get(horizon, 0.020)
        max_holding_bars = {
            "scalping": 3,
            "intraday": 6,
            "short_term": 5,
            "swing": 15,
        }.get(horizon, 5)
        atr_stop_mult = 1.8

        # --- 1. Bounded parameter search on the TRAIN slice only -----------------
        combo_trials: List[Dict[str, Any]] = []
        best_qualifying: Optional[tuple[Dict[str, Any], Dict[str, Any]]] = None
        best_qual_obj = float("-inf")
        best_any: Optional[tuple[Dict[str, Any], Dict[str, Any]]] = None
        best_any_obj = float("-inf")
        for idx, params in enumerate(combos):
            run = self._metrics_for(
                enriched,
                hypothesis.family,
                params,
                hypothesis.feature_toggles,
                horizon,
                split_by_symbol,
                "train",
                hypothesis.hypothesis_id,
                initial_capital,
                target_return_pct,
                atr_stop_mult,
                max_holding_bars,
            )
            metrics = run["metrics"]
            score = objective_score(metrics)
            qualifies = int(metrics["trades"]) >= settings.RESEARCH_MIN_TRAIN_TRADES
            combo_trials.append(
                {
                    "combo_index": idx,
                    "params": dict(params),
                    "train_metrics": metrics,
                    "objective": round(score, 4),
                    "meets_trade_floor": qualifies,
                }
            )
            if score > best_any_obj:
                best_any_obj = score
                best_any = (dict(params), run)
            if qualifies and score > best_qual_obj:
                best_qual_obj = score
                best_qualifying = (dict(params), run)

        # Prefer the best combo that clears the trade floor; fall back to best-any only
        # when no combo does (and those experiments are rejected on OOS sample size).
        chosen = best_qualifying or best_any
        if chosen is None:
            best_combo = dict(combos[0])
            best_content: Optional[Dict[str, Any]] = None
            base_obj = float("-inf")
        else:
            best_combo, best_content = chosen
            base_obj = objective_score(best_content["metrics"])
        oos_run = self._metrics_for(
            enriched,
            hypothesis.family,
            best_combo,
            hypothesis.feature_toggles,
            horizon,
            split_by_symbol,
            "oos",
            hypothesis.hypothesis_id,
            initial_capital,
            target_return_pct,
            atr_stop_mult,
            max_holding_bars,
        )
        oos_metrics = oos_run["metrics"]
        oos_regimes = oos_metrics.get("regime_performance", [])

        # --- 3. Paper replay on the untouched final slice -----------------------
        paper_run = self._metrics_for(
            enriched,
            hypothesis.family,
            best_combo,
            hypothesis.feature_toggles,
            horizon,
            split_by_symbol,
            "paper",
            hypothesis.hypothesis_id,
            initial_capital,
            target_return_pct,
            atr_stop_mult,
            max_holding_bars,
        )
        paper_summary = summarize_paper_replay(
            paper_run["trades"],
            bars_evaluated=paper_run["bars"],
            oos_expectancy_pct=float(oos_metrics.get("expectancy_pct", 0.0)),
            backtest_cost_bps=float(oos_metrics.get("avg_cost_bps", 0.0)),
        )
        paper_summary["sufficient_observations"] = (
            int(paper_summary.get("trades", 0)) >= settings.RESEARCH_PAPER_MIN_TRADES
        )

        # --- 4. Acceptance + predefined OOS promotion gate ----------------------
        thresholds = StrategyAcceptanceThresholds(
            min_net_expectancy_pct=settings.RESEARCH_PROMOTION_MIN_EXPECTANCY_PCT,
            min_oos_return_pct=0.0,
            max_drawdown_pct=settings.RESEARCH_PROMOTION_MAX_DRAWDOWN_PCT,
            min_regime_stability_ratio=settings.RESEARCH_PROMOTION_MIN_REGIME_STABILITY,
            min_independent_trades=settings.RESEARCH_OOS_MIN_TRADES,
            require_paper_confirmation=False,
        )
        acceptance = evaluate_acceptance(
            strategy_name=hypothesis.hypothesis_id,
            oos_trades=oos_run["trades"],
            oos_metrics=oos_metrics,
            regime_performance=oos_regimes,
            thresholds=thresholds,
        )
        promotion = oos_promotion_check(
            oos_metrics=oos_metrics,
            regime_performance=oos_regimes,
            min_trades=settings.RESEARCH_OOS_MIN_TRADES,
            min_expectancy_pct=settings.RESEARCH_PROMOTION_MIN_EXPECTANCY_PCT,
            min_profit_factor=settings.RESEARCH_PROMOTION_MIN_PF,
            max_drawdown_pct=settings.RESEARCH_PROMOTION_MAX_DRAWDOWN_PCT,
            min_regime_stability=settings.RESEARCH_PROMOTION_MIN_REGIME_STABILITY,
        )

        # --- 5. Bounded one-at-a-time feature ablation on TRAIN -----------------
        ablation: List[Dict[str, Any]] = []
        base_obj = objective_score(best_content["metrics"]) if best_content else 0.0
        for toggle, enabled in hypothesis.feature_toggles.items():
            flipped = dict(hypothesis.feature_toggles)
            flipped[toggle] = not bool(enabled)
            try:
                run = self._metrics_for(
                    enriched,
                    hypothesis.family,
                    best_combo,
                    flipped,
                    horizon,
                    split_by_symbol,
                    "train",
                    hypothesis.hypothesis_id,
                    initial_capital,
                    target_return_pct,
                    atr_stop_mult,
                    max_holding_bars,
                )
                ablated = objective_score(run["metrics"])
                ablation.append(
                    {
                        "toggle": toggle,
                        "baseline": bool(enabled),
                        "flipped_to": not bool(enabled),
                        "objective_delta": round(ablated - base_obj, 4),
                        "trades": int(run["metrics"].get("trades", 0)),
                    }
                )
            except Exception as exc:  # ablation must never break the experiment
                ablation.append({"toggle": toggle, "error": str(exc)})

        # --- 6. Lifecycle decision (never in-sample) ----------------------------
        if promotion["eligible"]:
            status = "CHALLENGER"
            decision_reasons = ["Passed all predefined OOS promotion rules"]
        else:
            status = "REJECTED"
            decision_reasons = list(promotion["failed_rules"]) or ["Did not clear OOS promotion gate"]

        record: Dict[str, Any] = {
            "hypothesis_id": hypothesis.hypothesis_id,
            "title": hypothesis.title,
            "category": hypothesis.category,
            "family": hypothesis.family,
            "description": hypothesis.description,
            "status": status,
            "code_version": RESEARCH_CODE_VERSION,
            "horizon": horizon,
            "params": dict(best_combo),
            "feature_toggles": dict(hypothesis.feature_toggles),
            "param_grid_size": len(combos),
            "combo_trials": combo_trials,
            "feature_ablation": ablation,
            "dataset": dataset.to_metadata(),
            "splits": {
                "train_ratio": settings.RESEARCH_TRAIN_RATIO,
                "oos_ratio": settings.RESEARCH_OOS_RATIO,
                "paper_ratio": settings.RESEARCH_PAPER_RATIO,
                "per_symbol": {
                    s: {
                        "total": p.total,
                        "train_end": p.train_end,
                        "oos_end": p.oos_end,
                        "train_bars": p.train_bars,
                        "oos_bars": p.oos_bars,
                        "paper_bars": p.paper_bars,
                    }
                    for s, p in split_by_symbol.items()
                },
            },
            "cost_assumptions": {
                "mode": "INTRADAY" if horizon in ("scalping", "intraday") else "DELIVERY",
                "initial_capital": initial_capital,
                "target_return_pct": target_return_pct,
                "atr_stop_mult": atr_stop_mult,
                "max_holding_bars": max_holding_bars,
                "note": "Indian statutory taxes, brokerage, spread, impact & gap-through-stop fills",
            },
            "metrics_is": best_content["metrics"] if best_content else {},
            "metrics_oos": oos_metrics,
            "metrics_paper_replay": paper_summary,
            "acceptance": acceptance,
            "promotion_check": promotion,
            "decision": status,
            "decision_reasons": decision_reasons,
        }

        if self.analyst is not None:
            try:
                record["analyst"] = self.analyst(record)
            except Exception as exc:
                record["analyst"] = {
                    "summary": f"Deterministic summary only (analyst unavailable: {exc})",
                    "provider": "deterministic_fallback",
                }
        else:
            record["analyst"] = deterministic_analyst(record)
        return record


def deterministic_analyst(record: Dict[str, Any]) -> Dict[str, str]:
    """Build an honest narrative purely from the computed numbers (no LLM)."""
    oos = record.get("metrics_oos", {}) or {}
    prom = record.get("promotion_check", {}) or {}
    is_ = record.get("metrics_is", {}) or {}
    failed = prom.get("failed_rules", []) or []
    verdict = "eligible challenger" if prom.get("eligible") else "rejected at OOS gate"
    summary = (
        f"{record.get('hypothesis_id')} ({record.get('category')}) was {verdict}. "
        f"In-sample: {int(is_.get('trades', 0))} trades, expectancy {is_.get('expectancy_pct', 0.0):+.2f}%, "
        f"PF {is_.get('profit_factor', 0.0):.2f}. "
        f"Out-of-sample: {int(oos.get('trades', 0))} trades, expectancy {oos.get('expectancy_pct', 0.0):+.2f}%, "
        f"PF {oos.get('profit_factor', 0.0):.2f}, max DD {oos.get('max_drawdown_pct', 0.0):.2f}%. "
    )
    if failed:
        summary += "Failing OOS rules: " + "; ".join(failed) + "."
    else:
        summary += "All predefined OOS rules passed; the strategy still requires paper validation and human approval before promotion."
    return {
        "summary": summary,
        "provider": "deterministic",
        "disclaimer": (
            "Analyst narrative only. Every number is computed deterministically from causal "
            "backtests; this is research, not investment advice or an execution instruction."
        ),
    }
