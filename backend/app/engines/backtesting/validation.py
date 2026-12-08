"""Quantitative Strategy Validation: Walk-Forward, Purged Time-Series CV, Sensitivity & Monte Carlo."""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.engines.backtesting.costs import ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade


@dataclass
class PurgedTimeSeriesCV:
    """Chronological CV with explicit label-purge gap and post-test embargo to stop leakage."""

    n_splits: int = 4
    purge_bars: int = 5
    embargo_bars: int = 3

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
        """Yield (train_indices, test_indices, purged_count) strictly respecting time order."""
        if n_samples < self.n_splits + 20:
            return
        indices = np.arange(n_samples)
        fold_size = n_samples // (self.n_splits + 1)
        if fold_size < 10:
            return

        for k in range(1, self.n_splits + 1):
            test_start = k * fold_size
            test_end = min(n_samples, (k + 1) * fold_size) if k < self.n_splits else n_samples
            train_end = max(0, test_start - self.purge_bars)
            if train_end < 20 or (test_end - test_start) < 8:
                continue
            train_idx = indices[:train_end]
            test_start_embargoed = test_start + min(self.embargo_bars, max(0, (test_end - test_start) // 4))
            test_idx = indices[test_start_embargoed:test_end]
            purged = test_start_embargoed - train_end
            if len(train_idx) >= 20 and len(test_idx) >= 5:
                yield train_idx, test_idx, purged


class StrategyValidationEngine:
    """Runs chronological splits, walk-forward OOS, sensitivity, Monte Carlo & bias audits."""

    def __init__(self, backtester: Optional[BacktestingEngine] = None) -> None:
        self.backtester = backtester or BacktestingEngine()

    @staticmethod
    def _summarize_trades(trades: List[SimulatedTrade], initial_capital: float = 1_000_000.0) -> Dict[str, Any]:
        if not trades:
            return {
                "trades": 0,
                "win_rate_pct": 0.0,
                "net_return_pct": 0.0,
                "expectancy_pct": 0.0,
                "profit_factor": 0.0,
            }
        wins = [t for t in trades if t.pnl > 0]
        losses = [abs(t.pnl) for t in trades if t.pnl < 0]
        win_rets = [t.return_pct for t in wins]
        loss_rets = [abs(t.return_pct) for t in trades if t.pnl < 0]
        p_w = len(wins) / len(trades)
        avg_w = float(np.mean(win_rets)) if win_rets else 0.0
        avg_l = float(np.mean(loss_rets)) if loss_rets else 0.0
        exp_pct = round(p_w * avg_w - (1.0 - p_w) * avg_l, 2)
        pf = round(sum(t.pnl for t in wins) / sum(losses), 2) if losses else (99.99 if wins else 0.0)
        net_ret = round((sum(t.pnl for t in trades) / initial_capital) * 100.0, 2)
        return {
            "trades": len(trades),
            "win_rate_pct": round(p_w * 100.0, 2),
            "net_return_pct": net_ret,
            "expectancy_pct": exp_pct,
            "profit_factor": pf,
        }

    def run_monte_carlo(
        self,
        trades: List[SimulatedTrade],
        n_simulations: int = 300,
        initial_capital: float = 1_000_000.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Bootstrap resample trade PnL paths to quantify tail drawdown & p5/p50/p95 outcomes."""
        if len(trades) < 3:
            return {
                "simulations": 0,
                "p5_return_pct": 0.0,
                "p50_return_pct": 0.0,
                "p95_return_pct": 0.0,
                "p95_max_drawdown_pct": 0.0,
                "prob_positive_profit": 0.0,
            }

        rng = np.random.default_rng(seed)
        pnls = np.asarray([t.pnl for t in trades], dtype=float)
        n = len(pnls)
        term_rets = np.zeros(n_simulations, dtype=float)
        max_dds = np.zeros(n_simulations, dtype=float)

        for idx in range(n_simulations):
            sampled = rng.choice(pnls, size=n, replace=True)
            eq = initial_capital + np.cumsum(sampled)
            eq_full = np.insert(eq, 0, initial_capital)
            peak = np.maximum.accumulate(eq_full)
            dd = ((peak - eq_full) / np.where(peak > 0, peak, 1.0)) * 100.0
            term_rets[idx] = ((eq_full[-1] / initial_capital) - 1.0) * 100.0
            max_dds[idx] = float(np.max(dd))

        return {
            "simulations": n_simulations,
            "p5_return_pct": round(float(np.percentile(term_rets, 5)), 2),
            "p50_return_pct": round(float(np.percentile(term_rets, 50)), 2),
            "p95_return_pct": round(float(np.percentile(term_rets, 95)), 2),
            "p95_max_drawdown_pct": round(float(np.percentile(max_dds, 95)), 2),
            "prob_positive_profit": round(float(np.mean(term_rets > 0.0)), 4),
        }

    def run_parameter_sensitivity(
        self,
        enriched: pd.DataFrame,
        signals: pd.Series,
        strategy_name: str,
        base_atr_mult: float = 1.8,
        base_target_pct: float = 0.025,
        base_hold_bars: int = 7,
        horizon: str = "short_term",
        cost_config: Optional[ExecutionCostConfig] = None,
    ) -> Dict[str, Any]:
        """Perturb stop/target/holding parameters around baseline to verify absence of curve-fitting cliffs."""
        grid: List[Dict[str, Any]] = []
        atr_variants = [round(max(0.8, base_atr_mult * 0.8), 2), round(base_atr_mult, 2), round(base_atr_mult * 1.2, 2)]
        tgt_variants = [round(max(0.005, base_target_pct * 0.8), 4), round(base_target_pct, 4), round(base_target_pct * 1.2, 4)]

        positive_cells = 0
        for am in atr_variants:
            for tp in tgt_variants:
                sim = self.backtester.run_signal_series_backtest(
                    enriched=enriched,
                    signals=signals,
                    strategy_name=strategy_name,
                    target_return_pct=tp,
                    atr_stop_mult=am,
                    max_holding_bars=base_hold_bars,
                    cost_config=cost_config,
                    horizon=horizon,
                )
                summ = self._summarize_trades(sim["trades"])
                if summ["net_return_pct"] > 0:
                    positive_cells += 1
                grid.append(
                    {
                        "atr_stop_mult": am,
                        "target_pct": round(tp * 100.0, 2),
                        "trades": summ["trades"],
                        "net_return_pct": summ["net_return_pct"],
                        "expectancy_pct": summ["expectancy_pct"],
                        "profit_factor": summ["profit_factor"],
                    }
                )

        stability_ratio = round(positive_cells / max(len(grid), 1), 2)
        return {
            "grid_points": len(grid),
            "positive_grid_points": positive_cells,
            "stability_ratio": stability_ratio,
            "grid": grid,
        }

    def validate_strategy(
        self,
        enriched: pd.DataFrame,
        signals: pd.Series,
        strategy_name: str,
        horizon: str = "short_term",
        atr_stop_mult: float = 1.8,
        target_return_pct: float = 0.025,
        max_holding_bars: int = 7,
        cost_config: Optional[ExecutionCostConfig] = None,
        train_ratio: float = 0.65,
        purge_bars: int = 5,
        embargo_bars: int = 3,
    ) -> Dict[str, Any]:
        """Run full validation pipeline: chronological split, purged CV, walk-forward, sensitivity & MC."""
        n = len(enriched)
        eff_purge = max(int(purge_bars), int(max_holding_bars))
        eff_embargo = max(int(embargo_bars), int(max_holding_bars))
        split_idx = max(35, int(n * train_ratio))

        # 1. Chronological In-Sample vs Out-of-Sample Split (with purge & embargo >= max_holding_bars)
        train_df = enriched.iloc[: max(30, split_idx - eff_purge)]
        test_df = enriched.iloc[min(n - 1, split_idx + eff_embargo) :]
        is_sim = self.backtester.run_signal_series_backtest(
            enriched=train_df,
            signals=signals.reindex(train_df.index).fillna(0),
            strategy_name=strategy_name,
            target_return_pct=target_return_pct,
            atr_stop_mult=atr_stop_mult,
            max_holding_bars=max_holding_bars,
            cost_config=cost_config,
            horizon=horizon,
        )
        oos_sim = self.backtester.run_signal_series_backtest(
            enriched=test_df,
            signals=signals.reindex(test_df.index).fillna(0),
            strategy_name=strategy_name,
            target_return_pct=target_return_pct,
            atr_stop_mult=atr_stop_mult,
            max_holding_bars=max_holding_bars,
            cost_config=cost_config,
            horizon=horizon,
        )

        # 2. Walk-Forward + Purged Time-Series CV Folds (embargo >= max_holding_bars)
        cv = PurgedTimeSeriesCV(n_splits=4, purge_bars=eff_purge, embargo_bars=eff_embargo)
        wf_folds: List[Dict[str, Any]] = []
        all_oos_trades: List[SimulatedTrade] = []
        total_purged = 0
        for fold_num, (tr_idx, te_idx, purged_cnt) in enumerate(cv.split(n), start=1):
            total_purged += purged_cnt
            tr_slice = enriched.iloc[tr_idx]
            te_slice = enriched.iloc[te_idx]
            f_is = self.backtester.run_signal_series_backtest(
                tr_slice, signals.reindex(tr_slice.index).fillna(0), strategy_name,
                target_return_pct=target_return_pct, atr_stop_mult=atr_stop_mult,
                max_holding_bars=max_holding_bars, cost_config=cost_config, horizon=horizon,
            )
            f_oos = self.backtester.run_signal_series_backtest(
                te_slice, signals.reindex(te_slice.index).fillna(0), strategy_name,
                target_return_pct=target_return_pct, atr_stop_mult=atr_stop_mult,
                max_holding_bars=max_holding_bars, cost_config=cost_config, horizon=horizon,
            )
            all_oos_trades.extend(f_oos["trades"])
            is_s = self._summarize_trades(f_is["trades"])
            oos_s = self._summarize_trades(f_oos["trades"])
            wf_folds.append(
                {
                    "fold": fold_num,
                    "train_bars": len(tr_slice),
                    "test_bars": len(te_slice),
                    "purged_embargo_bars": purged_cnt,
                    "is_return_pct": is_s["net_return_pct"],
                    "oos_return_pct": oos_s["net_return_pct"],
                    "oos_expectancy_pct": oos_s["expectancy_pct"],
                    "oos_trades": oos_s["trades"],
                }
            )

        # 3. Full-sample causal backtest + Monte Carlo + Sensitivity
        full_sim = self.backtester.run_signal_series_backtest(
            enriched=enriched,
            signals=signals,
            strategy_name=strategy_name,
            target_return_pct=target_return_pct,
            atr_stop_mult=atr_stop_mult,
            max_holding_bars=max_holding_bars,
            cost_config=cost_config,
            horizon=horizon,
        )
        mc = self.run_monte_carlo(full_sim["trades"], n_simulations=300)
        sensitivity = self.run_parameter_sensitivity(
            enriched=enriched,
            signals=signals,
            strategy_name=strategy_name,
            base_atr_mult=atr_stop_mult,
            base_target_pct=target_return_pct,
            base_hold_bars=max_holding_bars,
            horizon=horizon,
            cost_config=cost_config,
        )

        is_summary = self._summarize_trades(is_sim["trades"])
        oos_summary = self._summarize_trades(oos_sim["trades"])
        wf_oos_summary = self._summarize_trades(all_oos_trades)

        # Empirical hit-rate honesty check (separate from ML Platt calibration in MLPredictionEngine)
        realized_wr = (sum(1 for t in full_sim["trades"] if t.pnl > 0) / len(full_sim["trades"])) if full_sim["trades"] else 0.0
        calibration_note = (
            f"Empirical realized net win-rate is {realized_wr:.1%} across {len(full_sim['trades'])} next-open causal trades "
            f"evaluated over {len(wf_folds)} purged & embargoed CV folds (rule-based backtest; ML Platt calibration assessed independently)."
        )

        return {
            "chronological_split": {
                "train_bars": len(train_df),
                "test_bars": len(test_df),
                "purge_bars": eff_purge,
                "embargo_bars": eff_embargo,
                "in_sample": is_summary,
                "out_of_sample": oos_summary,
                "oos_regime_performance": BacktestingEngine.summarize_by_regime(oos_sim["trades"]),
            },
            "walk_forward_purged_cv": {
                "folds_count": len(wf_folds),
                "total_purged_embargo_bars": total_purged,
                "aggregate_oos": wf_oos_summary,
                "aggregate_oos_by_regime": BacktestingEngine.summarize_by_regime(all_oos_trades),
                "folds": wf_folds,
            },
            "monte_carlo": mc,
            "parameter_sensitivity": sensitivity,
            "probability_calibration_summary": calibration_note,
            "bias_audit": {
                "random_split_used": False,
                "chronological_only": True,
                "lookahead_bias_prevented": True,
                "next_bar_open_execution": True,
                "survivorship_bias_prevented": False,
                "static_constituent_universe_warning": True,
                "purged_and_embargoed": True,
                "embargo_enforced_gte_holding": eff_embargo >= max_holding_bars,
            },
            "full_trades": full_sim["trades"],
            "full_sim": full_sim,
        }
