"""Optuna Walk-Forward Strategy Optimizer with Independent Out-of-Sample Deployment Gate."""

from typing import Any, Dict, Optional

import optuna
import pandas as pd

from app.engines.backtesting.acceptance import (
    StrategyAcceptanceEvaluator,
    StrategyAcceptanceThresholds,
)
from app.engines.backtesting.costs import ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine
from app.engines.backtesting.validation import StrategyValidationEngine

optuna.logging.set_verbosity(optuna.logging.WARNING)


class OptunaStrategyOptimizer:
    """Optimizes strategy risk/target parameters on In-Sample data and gates via unseen OOS."""

    def __init__(
        self,
        backtester: Optional[BacktestingEngine] = None,
        validator: Optional[StrategyValidationEngine] = None,
    ) -> None:
        self.backtester = backtester or BacktestingEngine()
        self.validator = validator or StrategyValidationEngine(self.backtester)

    def optimize_walk_forward(
        self,
        enriched: pd.DataFrame,
        signals: pd.Series,
        strategy_name: str,
        horizon: str = "short_term",
        n_trials: int = 18,
        train_ratio: float = 0.65,
        purge_bars: int = 5,
        embargo_bars: int = 3,
        cost_config: Optional[ExecutionCostConfig] = None,
        acceptance_thresholds: Optional[StrategyAcceptanceThresholds] = None,
    ) -> Dict[str, Any]:
        """Optimize only on In-Sample bars; never auto-deploy unless independent OOS & acceptance pass."""
        n = len(enriched)
        if n < 70:
            return {
                "status": "insufficient_data",
                "strategy_name": strategy_name,
                "auto_deploy_approved": False,
                "deployment_gate_reason": "At least 70 historical bars required for chronological Optuna walk-forward.",
            }

        hold_bounds = (
            (1, 5)
            if horizon == "scalping"
            else (2, 8) if horizon == "intraday" else (3, 12) if horizon == "short_term" else (8, 30)
        )
        eff_purge = max(int(purge_bars), int(hold_bounds[1]))
        eff_embargo = max(int(embargo_bars), int(hold_bounds[1]))

        split_idx = max(45, int(n * train_ratio))
        train_df = enriched.iloc[: max(35, split_idx - eff_purge)]
        # Untouched holdout: the final ~15% of history is never used for tuning OR gating;
        # it only reports what the deployed params would have done on truly unseen data.
        holdout_n = max(10, int(n * 0.15))
        holdout_df = enriched.iloc[-holdout_n:]
        gate_end = n - holdout_n
        test_start = min(max(35, split_idx + eff_embargo), gate_end - 5)
        test_df = enriched.iloc[test_start:gate_end]
        train_sigs = signals.reindex(train_df.index).fillna(0)
        test_sigs = signals.reindex(test_df.index).fillna(0)
        holdout_sigs = signals.reindex(holdout_df.index).fillna(0)
        tgt_bounds = (
            (0.004, 0.014)
            if horizon == "scalping"
            else (0.008, 0.025) if horizon == "intraday" else (0.015, 0.045) if horizon == "short_term" else (0.035, 0.12)
        )

        def objective(trial: optuna.Trial) -> float:
            atr_mult = trial.suggest_float("atr_stop_mult", 1.1, 2.8, step=0.1)
            target_pct = trial.suggest_float("target_return_pct", tgt_bounds[0], tgt_bounds[1], step=0.002)
            hold_bars = trial.suggest_int("max_holding_bars", hold_bounds[0], hold_bounds[1])

            sim = self.backtester.run_signal_series_backtest(
                enriched=train_df,
                signals=train_sigs,
                strategy_name=strategy_name,
                target_return_pct=target_pct,
                atr_stop_mult=atr_mult,
                max_holding_bars=hold_bars,
                cost_config=cost_config,
                horizon=horizon,
            )
            trades = sim["trades"]
            if len(trades) < 4:
                return -50.0 + len(trades)
            summ = self.validator._summarize_trades(trades)
            # Penalize large drawdown and reward risk-adjusted net expectancy after costs
            return float(summ["expectancy_pct"] * 10.0 + (summ["profit_factor"] - 1.0) * 5.0 - sim["max_drawdown_pct"] * 0.4)

        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=max(5, n_trials))

        best = study.best_params
        best_atr = float(best.get("atr_stop_mult", 1.8))
        best_tgt = float(best.get("target_return_pct", 0.025))
        best_hold = int(best.get("max_holding_bars", 7))

        is_sim = self.backtester.run_signal_series_backtest(
            enriched=train_df,
            signals=train_sigs,
            strategy_name=strategy_name,
            target_return_pct=best_tgt,
            atr_stop_mult=best_atr,
            max_holding_bars=best_hold,
            cost_config=cost_config,
            horizon=horizon,
        )
        oos_sim = self.backtester.run_signal_series_backtest(
            enriched=test_df,
            signals=test_sigs,
            strategy_name=strategy_name,
            target_return_pct=best_tgt,
            atr_stop_mult=best_atr,
            max_holding_bars=best_hold,
            cost_config=cost_config,
            horizon=horizon,
        )

        # Untouched-holdout replay: reported for honesty, never feeds auto_deploy.
        holdout_sim = self.backtester.run_signal_series_backtest(
            enriched=holdout_df,
            signals=holdout_sigs,
            strategy_name=strategy_name,
            target_return_pct=best_tgt,
            atr_stop_mult=best_atr,
            max_holding_bars=best_hold,
            cost_config=cost_config,
            horizon=horizon,
        )
        holdout_summ = self.validator._summarize_trades(holdout_sim["trades"])

        # Parameter stability: one-at-a-time perturbation of the best params on IS data.
        # A sharp optimum (tiny neighbour change collapses expectancy) is an overfit tell.
        is_summ = self.validator._summarize_trades(is_sim["trades"])
        is_exp = float(is_summ["expectancy_pct"])
        stability_degradations: Dict[str, float] = {}
        perturbations = [
            ("atr_stop_mult", best_atr - 0.1, best_atr + 0.1),
            ("target_return_pct", max(0.002, best_tgt - 0.002), best_tgt + 0.002),
            ("max_holding_bars", max(hold_bounds[0], best_hold - 1), min(hold_bounds[1], best_hold + 1)),
        ]
        for pname, lo, hi in perturbations:
            worst = is_exp
            for pv in {lo, hi}:
                kw = {
                    "atr_stop_mult": best_atr,
                    "target_return_pct": best_tgt,
                    "max_holding_bars": best_hold,
                    pname: pv,
                }
                psim = self.backtester.run_signal_series_backtest(
                    enriched=train_df,
                    signals=train_sigs,
                    strategy_name=strategy_name,
                    cost_config=cost_config,
                    horizon=horizon,
                    **kw,
                )
                worst = min(worst, float(self.validator._summarize_trades(psim["trades"])["expectancy_pct"]))
            stability_degradations[pname] = round(is_exp - worst, 3)
        stability_ok = all(v <= max(0.05, abs(is_exp) * 0.5) for v in stability_degradations.values())

        oos_summ = self.validator._summarize_trades(oos_sim["trades"])

        # Build regime performance on OOS trades for independent acceptance gating
        regime_map: Dict[str, list] = {}
        for t in oos_sim["trades"]:
            regime_map.setdefault(t.regime, []).append(t)
        oos_regimes = [
            {
                "regime": r,
                "trades": len(ts),
                "avg_return_pct": sum(t.return_pct for t in ts) / len(ts),
            }
            for r, ts in regime_map.items()
        ]

        oos_eq_ret = oos_sim["equity_returns"]
        down = oos_eq_ret[oos_eq_ret < 0]
        oos_sortino = (
            float((oos_eq_ret.mean() / down.std(ddof=1)) * (252 ** 0.5))
            if len(down) > 2 and down.std(ddof=1) > 0
            else 0.0
        )
        oos_calmar = (
            round(oos_summ["net_return_pct"] / max(oos_sim["max_drawdown_pct"], 0.1), 2)
            if oos_sim["max_drawdown_pct"] > 0
            else 0.0
        )

        gate_thresholds = acceptance_thresholds or StrategyAcceptanceThresholds(min_independent_trades=5)
        acceptance = StrategyAcceptanceEvaluator.evaluate(
            strategy_name=strategy_name,
            trades=oos_sim["trades"],
            net_expectancy_pct=oos_summ["expectancy_pct"],
            oos_return_pct=oos_summ["net_return_pct"],
            max_drawdown_pct=oos_sim["max_drawdown_pct"],
            regime_performance=oos_regimes,
            profit_factor=oos_summ["profit_factor"],
            sortino_ratio=round(oos_sortino, 2),
            calmar_ratio=oos_calmar,
            thresholds=gate_thresholds,
        )

        # Never auto-deploy unless independent OOS metrics AND acceptance checks both pass!
        auto_deploy = bool(
            acceptance.accepted
            and stability_ok
            and oos_summ["expectancy_pct"] > 0.0
            and oos_summ["profit_factor"] > 1.05
        )
        gate_reason = (
            "Independent out-of-sample walk-forward validation PASSED; parameter set cleared for deployment."
            if auto_deploy
            else f"Auto-deployment BLOCKED: {'; '.join(acceptance.failed_rules) or 'Insufficient OOS edge'}"
        )

        return {
            "status": "completed",
            "strategy_name": strategy_name,
            "horizon": horizon,
            "trials_run": len(study.trials),
            "best_params": {
                "atr_stop_mult": round(best_atr, 2),
                "target_return_pct": round(best_tgt * 100.0, 2),
                "max_holding_bars": best_hold,
            },
            "in_sample": is_summ,
            "out_of_sample": oos_summ,
            "untouched_holdout": {
                **holdout_summ,
                "max_drawdown_pct": holdout_sim["max_drawdown_pct"],
                "note": "Final ~15% of history; reported only, never used for tuning or gating.",
            },
            "parameter_stability": {
                "one_at_a_time_expectancy_degradation": stability_degradations,
                "stable": stability_ok,
            },
            "oos_max_drawdown_pct": oos_sim["max_drawdown_pct"],
            "acceptance_report": acceptance.to_dict(),
            "auto_deploy_approved": auto_deploy,
            "deployment_gate_reason": gate_reason,
        }
