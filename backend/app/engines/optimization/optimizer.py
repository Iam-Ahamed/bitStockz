"""Strategy Optimization Engine powered by Optuna for walk-forward parameter search.

The search space is declared once (``SEARCH_SPACE``) and bounded by settings, so a caller
cannot widen it or run an unbounded number of trials. Tuning happens on the first 70 % of
bars only; the last 30 % is an untouched holdout that is reported but never used for
selection. A parameter-stability check rejects sharp optima: if the top trials disagree
widely on a parameter, the "best" value is an overfit artifact, not an edge.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd

from app.core.config import get_settings
from app.engines.backtesting.engine import BacktestingEngine

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Declared search space: parameter -> (low, high, step, kind). Never widened at runtime.
SEARCH_SPACE: Dict[str, Dict[str, Any]] = {
    "atr_stop_mult": {"low": 1.2, "high": 2.8, "step": 0.2, "kind": "float"},
    "target_return_pct": {"low": 0.018, "high": 0.034, "step": 0.002, "kind": "float"},
    "max_holding_bars": {"low": 3, "high": 10, "step": 1, "kind": "int"},
}

# Trials that return this value produced too few trades to be judged.
INVALID_TRIAL_SCORE = -10.0


class StrategyOptimizationEngine:
    """Optimizes stop-loss ATR multiplier and holding horizon on historical bars."""

    def __init__(self, backtester: BacktestingEngine | None = None) -> None:
        self.backtester = backtester or BacktestingEngine()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _suggest(trial: optuna.Trial, name: str) -> Any:
        spec = SEARCH_SPACE[name]
        if spec["kind"] == "int":
            return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), step=int(spec["step"]))
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), step=float(spec["step"]))

    @staticmethod
    def _parameter_stability(
        trials: List[optuna.trial.FrozenTrial],
        top_fraction: float,
        cv_max: float,
    ) -> Dict[str, Any]:
        """Measure how tightly the best trials agree on each parameter.

        A stable parameter has a low coefficient of variation (std / |mean|) across the
        top trials. High spread means many near-equal optima, i.e. the chosen value is
        not identified by the data.
        """
        valid = [t for t in trials if t.value is not None and float(t.value) > INVALID_TRIAL_SCORE]
        if not valid:
            return {"evaluated": False, "reason": "no valid trials", "stable": False, "per_parameter": {}}

        valid.sort(key=lambda t: float(t.value), reverse=True)
        top_n = max(2, int(round(len(valid) * max(0.05, min(1.0, top_fraction)))))
        top = valid[:top_n]

        per_param: Dict[str, Any] = {}
        stable = True
        for name in SEARCH_SPACE:
            values = [float(t.params[name]) for t in top if name in t.params]
            if len(values) < 2:
                per_param[name] = {"samples": len(values), "stable": False, "reason": "insufficient samples"}
                stable = False
                continue
            arr = np.asarray(values, dtype=float)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1))
            cv = abs(std / mean) if mean != 0 else float("inf")
            param_ok = bool(np.isfinite(cv) and cv <= cv_max)
            stable = stable and param_ok
            per_param[name] = {
                "samples": int(arr.size),
                "best": round(float(top[0].params.get(name, mean)), 4),
                "top_median": round(float(np.median(arr)), 4),
                "top_min": round(float(arr.min()), 4),
                "top_max": round(float(arr.max()), 4),
                "coefficient_of_variation": round(cv, 4) if np.isfinite(cv) else None,
                "stable": param_ok,
            }

        return {
            "evaluated": True,
            "top_trials": top_n,
            "cv_max": cv_max,
            "stable": stable,
            "per_parameter": per_param,
        }

    # ------------------------------------------------------------------ public API

    def optimize(
        self,
        df: pd.DataFrame,
        n_trials: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run chronological train-only Optuna search + untouched OOS validation (zero full-sample leakage)."""
        settings = get_settings()
        if df is None or len(df) < 80:
            return {
                "status": "insufficient_data",
                "best_params": {},
                "best_score": 0.0,
                "search_space": SEARCH_SPACE,
                "parameter_stability": {"evaluated": False, "stable": False},
            }

        requested = int(n_trials if n_trials is not None else settings.OPTUNA_MAX_TRIALS)
        capped_trials = max(1, min(requested, int(settings.OPTUNA_MAX_TRIALS)))
        timeout = int(timeout_seconds if timeout_seconds is not None else settings.OPTUNA_TIMEOUT_SECONDS)

        split_idx = int(len(df) * 0.70)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx + 5 :]

        def objective(trial: optuna.Trial) -> float:
            atr_mult = self._suggest(trial, "atr_stop_mult")
            target_ret = self._suggest(trial, "target_return_pct")
            max_bars = self._suggest(trial, "max_holding_bars")

            res = self.backtester.run_ema_momentum_backtest(
                df=train_df,
                target_return_pct=target_ret,
                atr_stop_mult=atr_mult,
                max_holding_bars=max_bars,
            )
            if res["total_trades"] < 3:
                return INVALID_TRIAL_SCORE
            return float(res["sharpe_ratio"]) - 0.1 * float(res["max_drawdown_pct"])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=capped_trials, timeout=timeout)

        stability = self._parameter_stability(
            list(study.trials),
            top_fraction=float(settings.OPTUNA_STABILITY_TOP_FRACTION),
            cv_max=float(settings.OPTUNA_STABILITY_CV_MAX),
        )

        best = dict(study.best_params)
        oos_res = (
            self.backtester.run_ema_momentum_backtest(
                df=test_df,
                target_return_pct=best["target_return_pct"],
                atr_stop_mult=best["atr_stop_mult"],
                max_holding_bars=best["max_holding_bars"],
            )
            if len(test_df) >= 40
            else {"total_return_pct": 0.0, "total_trades": 0}
        )

        return {
            "status": "completed",
            "n_trials": len(study.trials),
            "n_trials_requested": requested,
            "n_trials_capped": capped_trials,
            "timeout_seconds": timeout,
            "search_space": SEARCH_SPACE,
            "best_params": best,
            "best_score": round(float(study.best_value), 4),
            "parameter_stability": stability,
            "stability_passed": bool(stability.get("stable", False)),
            "oos_return_pct": oos_res.get("total_return_pct", 0.0),
            "oos_trades": oos_res.get("total_trades", 0),
            "holdout": {
                "bars": int(len(test_df)),
                "used_for_selection": False,
                "note": "Final 30 % of bars; reported only, never used for tuning.",
            },
        }
