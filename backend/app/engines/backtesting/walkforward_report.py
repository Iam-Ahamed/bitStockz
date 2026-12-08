"""Phase 3 Walk-Forward Before vs After OOS Benchmark across Indian Equities."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade
from app.engines.data_ingestion.event_guard import EventAndCorporateActionGuard
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.features import FEATURE_COLUMNS, FeatureEngineer
from app.engines.ml.models_tabular import calibrate_oof_probabilities
from app.engines.signals.entry_quality import EntryQualityEvaluator
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import SignalAction
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class WalkForwardComparisonRunner:
    """Honest out-of-sample walk-forward comparison: Legacy Unfiltered vs Institutional Phase 1-3 Pipeline."""

    def __init__(self) -> None:
        self.tech_engine = TechnicalAnalysisEngine()
        self.feat_eng = FeatureEngineer()
        self.backtester = BacktestingEngine(self.tech_engine)
        self.event_guard = EventAndCorporateActionGuard()

    @staticmethod
    def _simulate_legacy_close_to_close(
        df: pd.DataFrame,
        signals: pd.Series,
        holding_bars: int = 5,
    ) -> List[Dict[str, Any]]:
        """Legacy 'Before' simulation: signal-bar close entry, 5-bar fixed exit, zero transaction costs."""
        closes = df["close"].to_numpy(dtype=float)
        sigs = signals.reindex(df.index).fillna(0).to_numpy(dtype=int)
        trades: List[Dict[str, Any]] = []
        i = 0
        n = len(closes)
        while i + holding_bars < n:
            if sigs[i] != 0 and closes[i] > 0:
                entry = closes[i]
                exit_p = closes[i + holding_bars]
                ret = ((exit_p / entry) - 1.0) * 100.0 if sigs[i] > 0 else ((entry / exit_p) - 1.0) * 100.0
                trades.append({"return_pct": float(ret), "pnl": float(ret * 1000.0), "regime": "LEGACY_UNTRACKED"})
                i += holding_bars + 1
            else:
                i += 1
        return trades

    @staticmethod
    def _metrics_from_returns(
        trades: List[Dict[str, Any]],
        total_costs_inr: float = 0.0,
        bars_evaluated: int = 250,
    ) -> Dict[str, Any]:
        if not trades:
            return {
                "trades": 0,
                "precision_win_rate_pct": 0.0,
                "expectancy_pct": 0.0,
                "profit_factor": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe_ratio": 0.0,
                "deflated_sharpe_ratio": 0.0,
                "mc_drawdown_bands_pct": {"p5": 0.0, "p50": 0.0, "p95": 0.0},
                "total_return_pct": 0.0,
                "total_execution_costs_inr": round(total_costs_inr, 2),
            }
        rets = np.asarray([t["return_pct"] for t in trades], dtype=float)
        pnls = np.asarray([t["pnl"] for t in trades], dtype=float)
        wins = pnls[pnls > 0]
        losses = np.abs(pnls[pnls < 0])
        pw = float(len(wins) / len(trades))
        avg_w = float(np.mean(rets[rets > 0])) if np.any(rets > 0) else 0.0
        avg_l = float(np.mean(np.abs(rets[rets < 0]))) if np.any(rets < 0) else 0.0
        expectancy = pw * avg_w - (1.0 - pw) * avg_l
        pf = float(np.sum(wins) / np.sum(losses)) if np.sum(losses) > 0 else (99.99 if np.sum(wins) > 0 else 0.0)

        eq = 1_000_000.0 + np.cumsum(pnls)
        eq_full = np.insert(eq, 0, 1_000_000.0)
        peak = np.maximum.accumulate(eq_full)
        dd = ((peak - eq_full) / np.where(peak > 0, peak, 1.0)) * 100.0
        max_dd = float(np.max(dd)) if len(dd) else 0.0
        std_r = float(np.std(rets, ddof=1)) if len(rets) > 2 else 0.0
        sharpe = float((np.mean(rets) / std_r) * np.sqrt(max(1.0, len(trades) / max(1.0, bars_evaluated / 252.0)))) if std_r > 0 else 0.0
        net_ret_pct = ((eq_full[-1] / 1_000_000.0) - 1.0) * 100.0

        return {
            "trades": len(trades),
            "precision_win_rate_pct": round(pw * 100.0, 2),
            "expectancy_pct": round(expectancy, 2),
            "profit_factor": round(min(pf, 99.99), 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio": round(sharpe, 2),
            "deflated_sharpe_ratio": WalkForwardComparisonRunner._deflated_sharpe(
                sharpe, len(trades), bars_evaluated=bars_evaluated
            ),
            "mc_drawdown_bands_pct": WalkForwardComparisonRunner._mc_drawdown_bands(pnls),
            "total_return_pct": round(net_ret_pct, 2),
            "total_execution_costs_inr": round(total_costs_inr, 2),
        }

    @staticmethod
    def _deflated_sharpe(sharpe: float, n_trades: int, bars_evaluated: int = 500, n_trials: int = 50) -> float:
        """Approximate deflated Sharpe (Bailey & Lopez de Prado flavour).

        The expected maximum Sharpe of ``n_trials`` zero-edge strategies is
        ``E[max] ~ ((1-g)*z + g*z^3/6)`` with ``z = Phi^-1(1 - 1/N)``. In annualised
        units the selection hurdle is roughly ``E[max] * sqrt(252 / bars_evaluated)``;
        we subtract it from the observed Sharpe so a Sharpe that only exists because
        many variants were tried is visibly deflated. Documented approximation — the
        exact DSR also adjusts for skew/kurtosis of returns.
        """
        if n_trials < 2:
            return sharpe
        euler_gamma = 0.5772156649
        try:
            from scipy.stats import norm

            z = float(norm.ppf(1.0 - 1.0 / n_trials))
        except Exception:
            z = float(np.log(max(2, n_trials)))
        e_max = (1.0 - euler_gamma) * z + euler_gamma * (z ** 3) / 6.0
        hurdle = e_max * np.sqrt(252.0 / max(1.0, bars_evaluated))
        return round(float(sharpe - hurdle), 3)

    @staticmethod
    def _mc_drawdown_bands(pnls: np.ndarray, n_sims: int = 500, seed: int = 7) -> Dict[str, float]:
        """Monte Carlo max-drawdown bands by bootstrapping the trade PnL sequence."""
        arr = np.asarray(pnls, dtype=float)
        if len(arr) < 5:
            return {"p5": 0.0, "p50": 0.0, "p95": 0.0}
        rng = np.random.default_rng(seed)
        dds: List[float] = []
        capital = 1_000_000.0
        for _ in range(n_sims):
            order = rng.permutation(arr)
            eq = capital + np.cumsum(order)
            eq_full = np.insert(eq, 0, capital)
            peak = np.maximum.accumulate(eq_full)
            dd = ((peak - eq_full) / np.where(peak > 0, peak, 1.0)) * 100.0
            dds.append(float(np.max(dd)))
        dds_arr = np.asarray(dds)
        return {
            "p5": round(float(np.percentile(dds_arr, 5)), 2),
            "p50": round(float(np.percentile(dds_arr, 50)), 2),
            "p95": round(float(np.percentile(dds_arr, 95)), 2),
        }

    def run_on_datasets(
        self,
        datasets: List[Tuple[str, pd.DataFrame, Optional[pd.DataFrame]]],
        horizon: str = "short_term",
        n_folds: int = 3,
    ) -> Dict[str, Any]:
        """Run strict chronological walk-forward Before vs After benchmark across supplied datasets."""
        settings = get_settings()
        fwd_bars = self.feat_eng.horizon_forward_bars(horizon)
        hold_bars = {"scalping": 3, "intraday": 4, "short_term": 7, "swing": 20}.get(horizon, 7)
        target_ret = self.feat_eng.horizon_target_return(horizon)
        embargo = max(fwd_bars, hold_bars, int(settings.WF_MIN_EMBARGO_BARS))

        before_all_trades: List[Dict[str, Any]] = []
        after_all_trades: List[SimulatedTrade] = []
        per_stock_rows: List[Dict[str, Any]] = []
        rejection_counts: Dict[str, int] = {}
        total_before_sigs = 0
        total_after_sigs = 0

        for sym, df, bench_df in datasets:
            if df is None or len(df) < 160:
                continue
            enriched = self.tech_engine.compute_dataframe(df, benchmark_df=bench_df)
            X_all, y_dir_all, _, _, _ = self.feat_eng.prepare_supervised_dataset(enriched, horizon=horizon)
            if len(X_all) < 110 or y_dir_all.nunique() < 2:
                continue

            regimes = QuantitativeRegimeDetector.classify_causal_regime_series(enriched)
            prior_20_hi = enriched["high"].shift(1).rolling(20, min_periods=5).max()
            prior_20_lo = enriched["low"].shift(1).rolling(20, min_periods=5).min()
            dealing_pos = ((enriched["close"] - prior_20_lo) / (prior_20_hi - prior_20_lo).replace(0.0, np.nan) * 100.0).fillna(50.0)
            swing_10_hi = enriched["high"].shift(1).rolling(10, min_periods=3).max()

            n_x = len(X_all)
            fold_sz = max(25, (n_x - 80) // n_folds)
            stock_before_trades: List[Dict[str, Any]] = []
            stock_after_trades: List[SimulatedTrade] = []

            for f in range(n_folds):
                raw_test_start = 80 + f * fold_sz
                test_end = min(n_x, raw_test_start + fold_sz) if f < n_folds - 1 else n_x
                train_end = max(50, raw_test_start - fwd_bars)
                val_start = raw_test_start + min(embargo, max(1, (test_end - raw_test_start) // 3))
                if train_end < 50 or (test_end - val_start) < 12 or y_dir_all.iloc[:train_end].nunique() < 2:
                    continue

                # Train OOS fold ML model + Platt/Isotonic calibrator strictly on train slice
                X_tr, y_tr = X_all.iloc[:train_end], y_dir_all.iloc[:train_end]
                split_in = max(30, int(len(X_tr) * 0.75))
                cal_split_tr, cal_split_val = X_tr.iloc[: max(20, split_in - fwd_bars)], X_tr.iloc[split_in:]
                y_in_tr, y_in_val = y_tr.iloc[: max(20, split_in - fwd_bars)], y_tr.iloc[split_in:]

                fold_xgb = XGBClassifier(n_estimators=70, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=1)
                fold_xgb.fit(X_tr, y_tr)
                X_te = X_all.iloc[val_start:test_end]
                raw_te_probs = fold_xgb.predict_proba(X_te)[:, 1]
                cal_te_probs = raw_te_probs.copy()

                if len(cal_split_tr) >= 20 and len(cal_split_val) >= 15 and y_in_tr.nunique() == 2 and y_in_val.nunique() == 2:
                    try:
                        sub_xgb = XGBClassifier(n_estimators=50, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=1)
                        sub_xgb.fit(cal_split_tr, y_in_tr)
                        oof_p = sub_xgb.predict_proba(cal_split_val)[:, 1]
                        cal = LogisticRegression(C=1.0, max_iter=200).fit(oof_p.reshape(-1, 1), y_in_val)
                        cal_te_probs = np.clip(cal.predict_proba(raw_te_probs.reshape(-1, 1))[:, 1], 0.01, 0.99)
                    except Exception:
                        pass

                te_index = X_te.index
                df_te_slice = enriched.loc[te_index[0] :]

                legacy_sigs = pd.Series(0, index=df_te_slice.index)
                inst_sigs = pd.Series(0, index=df_te_slice.index)

                prob_map = dict(zip(te_index, cal_te_probs))
                for ts in te_index:
                    row = enriched.loc[ts]
                    close = float(row["close"])
                    ema_9 = float(row["ema_9"])
                    ema_20 = float(row["ema_20"])
                    ema_50 = float(row["ema_50"])
                    rsi = float(row["rsi_14"])
                    adx = float(row["adx_14"])
                    atr = max(float(row["atr_14"]), close * 0.005)
                    macd_hist = float(row["macd_hist"])
                    rel_vol = float(row["relative_volume"])
                    reg_bar = str(regimes.loc[ts])
                    ml_p = float(prob_map[ts])

                    # Baseline ("Before"): raw technical momentum bull signal regardless of ML/zone/overext
                    legacy_bull = (close > ema_20) and (ema_9 > ema_20) and (rsi >= 50.0) and (adx >= 16.0 or macd_hist > 0)
                    if not legacy_bull:
                        continue

                    legacy_sigs.loc[ts] = 1
                    total_before_sigs += 1

                    # Phase 1-3 Institutional Gates ("After"):
                    # 1. ML calibrated probability veto
                    if ml_p < float(settings.MIN_ML_BULLISH_PROB_FOR_BUY):
                        rejection_counts["ML_VETO"] = rejection_counts.get("ML_VETO", 0) + 1
                        continue
                    # 2. Unusual shock regime block
                    if reg_bar == "UNUSUAL_MARKET_CONDITIONS":
                        rejection_counts["UNUSUAL_REGIME"] = rejection_counts.get("UNUSUAL_REGIME", 0) + 1
                        continue
                    # 3. Corporate action jump guard
                    tail_slice = enriched.loc[:ts].tail(5)
                    if self.event_guard.evaluate(sym, tail_slice)["blocked"]:
                        rejection_counts["CORPORATE_ACTION_GUARD"] = rejection_counts.get("CORPORATE_ACTION_GUARD", 0) + 1
                        continue

                    # 4. Phase 2 Entry-Quality Gates (Premium/Discount, Overextension, HTF R:R, Structure)
                    ict_zone = "PREMIUM" if float(dealing_pos.loc[ts]) > 65.0 else ("DISCOUNT" if float(dealing_pos.loc[ts]) < 35.0 else "EQUILIBRIUM")
                    res_20 = float(prior_20_hi.loc[ts]) if pd.notna(prior_20_hi.loc[ts]) else close * 1.1
                    bos_ev = ["BULLISH_BOS"] if (pd.notna(swing_10_hi.loc[ts]) and close > float(swing_10_hi.loc[ts])) else []
                    brk_ev = ["20D_HIGH_BREAKOUT"] if close >= res_20 * 0.998 else []
                    tech_bar = {
                        "close": close,
                        "ema_9": ema_9,
                        "ema_20": ema_20,
                        "ema_50": ema_50,
                        "vwap": float(row.get("vwap", close)),
                        "atr_14": atr,
                        "rsi_14": rsi,
                        "relative_volume": rel_vol,
                        "ema_50_slope_pct": float(row.get("ema_50_slope_pct", 0.0)),
                        "dist_ema20_atr": float(row.get("dist_ema20_atr", (close - ema_20) / atr)),
                        "beta_vs_nifty": float(row.get("beta_vs_nifty", 1.0)),
                        "beta_adjusted_alpha_10_pct": float(row.get("beta_adjusted_alpha_10_pct", 0.0)),
                    }
                    eq = EntryQualityEvaluator.evaluate(
                        proposed_action=SignalAction.BUY,
                        technical=tech_bar,
                        price_action={"nearest_resistance": res_20 if res_20 > close * 1.005 else None, "breakouts": brk_ev},
                        smc={"bos_events": bos_ev, "fvgs": []},
                        ict={"zone": ict_zone, "dealing_range_high": res_20, "dealing_position_pct": round(float(dealing_pos.loc[ts]), 1)},
                        mtf={"all_items": [{"timeframe": "1d", "rsi_14": rsi, "nearest_resistance": res_20 if res_20 > close * 1.005 else None}]},
                        risk_per_share=max(atr * float(settings.MIN_STOP_ATR_MULT), close * 0.005),
                        market_breadth_pct=55.0,
                    )
                    if not eq["all_passed"]:
                        for g in eq["gates"]:
                            if not g["passed"]:
                                rejection_counts[g["gate"]] = rejection_counts.get(g["gate"], 0) + 1
                        continue

                    inst_sigs.loc[ts] = 1
                    total_after_sigs += 1

                # Simulate Before (close-to-close zero cost) & After (strict next-open + India delivery costs)
                f_before = self._simulate_legacy_close_to_close(df_te_slice, legacy_sigs, holding_bars=5)
                stock_before_trades.extend(f_before)

                if len(df_te_slice) >= 40:
                    f_after_sim = self.backtester.run_signal_series_backtest(
                        enriched=df_te_slice,
                        signals=inst_sigs,
                        strategy_name="Phase1_3_Institutional",
                        target_return_pct=target_ret,
                        atr_stop_mult=max(1.5, float(settings.MIN_STOP_ATR_MULT)),
                        max_holding_bars=hold_bars,
                        horizon=horizon,
                        execute_next_open=True,
                    )
                    stock_after_trades.extend(f_after_sim["trades"])

            before_all_trades.extend(stock_before_trades)
            after_all_trades.extend(stock_after_trades)

            b_m = self._metrics_from_returns(stock_before_trades, bars_evaluated=len(enriched))
            a_m = self._metrics_from_returns(
                [{"return_pct": t.return_pct, "pnl": t.pnl} for t in stock_after_trades],
                total_costs_inr=sum(t.execution_cost_inr for t in stock_after_trades),
                bars_evaluated=len(enriched),
            )
            per_stock_rows.append({"symbol": sym, "before": b_m, "after": a_m})

        agg_before = self._metrics_from_returns(before_all_trades, total_costs_inr=0.0, bars_evaluated=500)
        agg_after = self._metrics_from_returns(
            [{"return_pct": t.return_pct, "pnl": t.pnl} for t in after_all_trades],
            total_costs_inr=sum(t.execution_cost_inr for t in after_all_trades),
            bars_evaluated=500,
        )
        regime_breakdown = BacktestingEngine.summarize_by_regime(after_all_trades)

        sig_red = (
            round((1.0 - (total_after_sigs / max(1, total_before_sigs))) * 100.0, 2)
            if total_before_sigs > 0
            else 0.0
        )
        deltas = {
            "precision_delta_pct": round(agg_after["precision_win_rate_pct"] - agg_before["precision_win_rate_pct"], 2),
            "expectancy_delta_pct": round(agg_after["expectancy_pct"] - agg_before["expectancy_pct"], 2),
            "profit_factor_delta": round(agg_after["profit_factor"] - agg_before["profit_factor"], 2),
            "max_drawdown_delta_pct": round(agg_after["max_drawdown_pct"] - agg_before["max_drawdown_pct"], 2),
            "sharpe_delta": round(agg_after["sharpe_ratio"] - agg_before["sharpe_ratio"], 2),
            "signal_reduction_pct": sig_red,
        }

        if agg_after["trades"] == 0:
            verdict = "Institutional filters blocked all OOS setups (0 qualifying signals met calibrated ML + structure + R:R criteria)."
        elif agg_after["expectancy_pct"] > agg_before["expectancy_pct"] and agg_after["profit_factor"] > agg_before["profit_factor"]:
            verdict = (
                f"After-pipeline improved OOS expectancy ({agg_before['expectancy_pct']:+.2f}% -> {agg_after['expectancy_pct']:+.2f}% net of costs) "
                f"and Profit Factor ({agg_before['profit_factor']:.2f} -> {agg_after['profit_factor']:.2f}) while filtering {sig_red:.1f}% of raw signals."
            )
        else:
            verdict = (
                f"Honest OOS note: strict next-open + India costs yielded expectancy {agg_after['expectancy_pct']:+.2f}% "
                f"(PF={agg_after['profit_factor']:.2f}) vs zero-cost close-to-close {agg_before['expectancy_pct']:+.2f}% (PF={agg_before['profit_factor']:.2f}); "
                f"filters suppressed {sig_red:.1f}% of weak signals across {agg_after['trades']} net trades."
            )

        return {
            "horizon": horizon,
            "embargo_bars_enforced": embargo,
            "stocks_evaluated": len(per_stock_rows),
            "signal_counts": {
                "before_raw_signals": total_before_sigs,
                "after_filtered_signals": total_after_sigs,
                "signal_reduction_pct": sig_red,
                "rejection_breakdown": rejection_counts,
            },
            "baseline_before": agg_before,
            "institutional_after": agg_after,
            "deltas": deltas,
            "after_regime_breakdown": regime_breakdown,
            "per_stock": per_stock_rows,
            "honest_assessment": verdict,
        }
