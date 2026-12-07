"""Strategy Optimization Engine powered by Optuna for walk-forward parameter search."""

from typing import Any, Dict

import optuna
import pandas as pd

from app.engines.backtesting.engine import BacktestingEngine

optuna.logging.set_verbosity(optuna.logging.WARNING)


class StrategyOptimizationEngine:
    """Optimizes stop-loss ATR multiplier and holding horizon on historical bars."""

    def __init__(self, backtester: BacktestingEngine | None = None) -> None:
        self.backtester = backtester or BacktestingEngine()

    def optimize(self, df: pd.DataFrame, n_trials: int = 12) -> Dict[str, Any]:
        """Run chronological train-only Optuna search + untouched OOS validation (zero full-sample leakage)."""
        if df is None or len(df) < 80:
            return {"status": "insufficient_data", "best_params": {}, "best_score": 0.0}

        split_idx = int(len(df) * 0.70)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx + 5 :]

        def objective(trial: optuna.Trial) -> float:
            atr_mult = trial.suggest_float("atr_stop_mult", 1.2, 2.8, step=0.2)
            target_ret = trial.suggest_float("target_return_pct", 0.018, 0.035, step=0.002)
            max_bars = trial.suggest_int("max_holding_bars", 3, 10)

            res = self.backtester.run_ema_momentum_backtest(
                df=train_df,
                target_return_pct=target_ret,
                atr_stop_mult=atr_mult,
                max_holding_bars=max_bars,
            )
            if res["total_trades"] < 3:
                return -10.0
            return float(res["sharpe_ratio"]) - 0.1 * float(res["max_drawdown_pct"])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        oos_res = self.backtester.run_ema_momentum_backtest(
            df=test_df,
            target_return_pct=study.best_params["target_return_pct"],
            atr_stop_mult=study.best_params["atr_stop_mult"],
            max_holding_bars=study.best_params["max_holding_bars"],
        ) if len(test_df) >= 40 else {"total_return_pct": 0.0, "total_trades": 0}

        return {
            "status": "completed",
            "n_trials": n_trials,
            "best_params": study.best_params,
            "best_score": round(float(study.best_value), 4),
            "oos_return_pct": oos_res.get("total_return_pct", 0.0),
            "oos_trades": oos_res.get("total_trades", 0),
        }
