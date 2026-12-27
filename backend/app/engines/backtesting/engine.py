"""Backtesting Engine evaluating empirical strategy performance on historical OHLCV bars."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.registry import StrategyRegistry
from app.engines.technical.indicators import TechnicalAnalysisEngine


@dataclass
class SimulatedTrade:
    side: str
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float
    return_pct: float
    exit_reason: str
    strategy_name: str = "EMA_Momentum"
    regime: str = "SIDEWAYS_MARKET"
    gross_pnl: float = 0.0
    execution_cost_inr: float = 0.0
    holding_bars: int = 1
    gap_through_stop: bool = False
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    partial_fill: bool = False
    requested_quantity: int = 0


class BacktestingEngine:
    """Walk-forward bar-by-bar simulator with slippage, brokerage, and ATR stops."""

    def __init__(
        self,
        technical_engine: TechnicalAnalysisEngine | None = None,
        brokerage_bps: float = 5.0,
    ) -> None:
        self.technical_engine = technical_engine or TechnicalAnalysisEngine()
        self.brokerage_bps = brokerage_bps

    @staticmethod
    def summarize_simulation(sim: Dict[str, Any], bars_evaluated: int) -> Dict[str, object]:
        """Compute canonical Sharpe, Sortino, win-rate, profit-factor & expectancy from simulation output."""
        trades: List[SimulatedTrade] = sim["trades"]
        eq_returns: pd.Series = sim["equity_returns"]
        sharpe = 0.0
        if len(eq_returns) > 2 and eq_returns.std(ddof=1) > 0:
            sharpe = float((eq_returns.mean() / eq_returns.std(ddof=1)) * np.sqrt(252))
        downside = eq_returns[eq_returns < 0]
        sortino = 0.0
        if len(downside) > 2 and downside.std(ddof=1) > 0:
            sortino = float((eq_returns.mean() / downside.std(ddof=1)) * np.sqrt(252))

        wins = [t.pnl for t in trades if t.pnl > 0]
        losses = [abs(t.pnl) for t in trades if t.pnl < 0]
        win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
        profit_factor = (sum(wins) / sum(losses)) if losses else (99.99 if wins else 0.0)
        win_rets = [t.return_pct for t in trades if t.return_pct > 0]
        loss_rets = [abs(t.return_pct) for t in trades if t.return_pct < 0]
        avg_return_pct = float(np.mean([t.return_pct for t in trades])) if trades else 0.0
        avg_loss_pct = float(np.mean(loss_rets)) if loss_rets else 0.0
        expectancy_pct = 0.0
        if trades:
            p_win = len(win_rets) / len(trades)
            avg_w = float(np.mean(win_rets)) if win_rets else 0.0
            expectancy_pct = p_win * avg_w - (1.0 - p_win) * avg_loss_pct

        return {
            "bars_evaluated": int(bars_evaluated),
            "total_trades": len(trades),
            "win_rate_pct": round(win_rate, 2),
            "total_return_pct": sim["total_return_pct"],
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "max_drawdown_pct": sim["max_drawdown_pct"],
            "profit_factor": round(float(profit_factor), 2),
            "expectancy_pct": round(expectancy_pct, 2),
            "avg_return_pct": round(avg_return_pct, 2),
            "avg_loss_pct": round(avg_loss_pct, 2),
            "trades": trades,
        }

    def run_ema_momentum_backtest(
        self,
        df: pd.DataFrame,
        initial_capital: float = 1_000_000.0,
        target_return_pct: float = 0.025,
        atr_stop_mult: float = 1.8,
        max_holding_bars: int = 7,
    ) -> Dict[str, object]:
        """Simulate short-term (2-7 bar) momentum + RSI pullbacks on real OHLCV data with execution costs."""
        if df is None or len(df) < 40:
            return {
                "bars_evaluated": 0,
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "total_return_pct": 0.0,
                "sharpe_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "trades": [],
            }

        enriched = self.technical_engine.compute_dataframe(df)
        prev_ema9 = enriched["ema_9"].shift(1)
        prev_ema21 = enriched["ema_21"].shift(1)
        bull_cond = (
            (prev_ema9 > prev_ema21)
            & (enriched["close"] > enriched["ema_50"])
            & (enriched["rsi_14"] >= 48.0)
            & (enriched["rsi_14"] <= 68.0)
            & (enriched["macd_hist"] > 0)
        )
        sig_series = pd.Series(np.where(bull_cond, 1, 0), index=enriched.index)

        sim = self.run_signal_series_backtest(
            enriched=enriched,
            signals=sig_series,
            strategy_name="EMA_Momentum",
            initial_capital=initial_capital,
            target_return_pct=target_return_pct,
            atr_stop_mult=atr_stop_mult,
            max_holding_bars=max_holding_bars,
            horizon="short_term",
        )
        return self.summarize_simulation(sim, len(enriched))

    @staticmethod
    def _classify_bar_regime(row: pd.Series) -> str:
        df_row = pd.DataFrame([row])
        res = QuantitativeRegimeDetector.classify_causal_regime_series(df_row)
        return str(res.iloc[0]) if not res.empty else "SIDEWAYS_MARKET"

    @staticmethod
    def summarize_by_regime(trades: List[SimulatedTrade]) -> List[Dict[str, Any]]:
        """Group net trade statistics (PF, expectancy, win-rate, PnL) by entry market regime."""
        regime_map: Dict[str, List[SimulatedTrade]] = {}
        for t in trades:
            regime_map.setdefault(t.regime, []).append(t)
        rows: List[Dict[str, Any]] = []
        for r, ts in sorted(regime_map.items(), key=lambda kv: len(kv[1]), reverse=True):
            wins = [t for t in ts if t.pnl > 0]
            losses = [t for t in ts if t.pnl < 0]
            pw = len(wins) / len(ts)
            avg_w = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
            avg_l = float(np.mean([abs(t.return_pct) for t in losses])) if losses else 0.0
            exp_pct = round(pw * avg_w - (1.0 - pw) * avg_l, 2)
            w_pnl = sum(t.pnl for t in wins)
            l_pnl = sum(abs(t.pnl) for t in losses)
            pf = round(w_pnl / l_pnl, 2) if l_pnl > 0 else (99.99 if w_pnl > 0 else 0.0)
            rows.append(
                {
                    "regime": r,
                    "trades": len(ts),
                    "win_rate_pct": round(pw * 100.0, 2),
                    "profit_factor": pf,
                    "expectancy_pct": exp_pct,
                    "avg_return_pct": round(float(np.mean([t.return_pct for t in ts])), 2),
                    "pnl": round(sum(t.pnl for t in ts), 2),
                }
            )
        return rows

    def run_signal_series_backtest(
        self,
        enriched: pd.DataFrame,
        signals: pd.Series,
        strategy_name: str,
        initial_capital: float = 1_000_000.0,
        target_return_pct: float = 0.025,
        atr_stop_mult: float = 1.8,
        max_holding_bars: int = 7,
        cost_config: Optional[ExecutionCostConfig] = None,
        horizon: str = "short_term",
        execute_next_open: bool = True,
        target_prices: Optional[pd.Series] = None,
        stop_prices: Optional[pd.Series] = None,
        max_volume_participation: Optional[float] = 0.05,
        circuit_limit_pct: Optional[float] = None,
        use_executable_prices: bool = False,
        trailing_atr_mult: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Causal walk-forward simulation with Indian statutory taxes, spread, impact & gap-through-stop fills.

        ``target_prices`` (optional) aligns per-bar exit targets with ``signals``. When a
        trade's own target is present and on the correct side of the fill, the exit uses it
        instead of the fixed ``target_return_pct``. The production risk plan names its own
        ``target_1``, so a fixed percentage measures a rule the platform does not trade.
        """
        if not execute_next_open:
            raise ValueError("Strict zero-lookahead policy enforces execute_next_open=True; same-bar close entry is forbidden.")
        if enriched is None or len(enriched) < 40:
            return {
                "total_trades": 0,
                "trades": [],
                "equity_returns": pd.Series(dtype=float),
                "max_drawdown_pct": 0.0,
                "total_return_pct": 0.0,
                "gross_return_pct": 0.0,
                "total_execution_costs_inr": 0.0,
                "cost_breakdown": {},
            }

        trade_mode = "INTRADAY" if horizon in ("scalping", "intraday") else "DELIVERY"
        cost_calc = ExecutionCostCalculator(
            cost_config or ExecutionCostConfig(mode=trade_mode)
        )

        capital = initial_capital
        equity_curve: List[float] = [capital]
        trades: List[SimulatedTrade] = []

        in_pos = False
        side = "BUY"
        entry_price = 0.0
        entry_idx = 0
        entry_time = ""
        entry_regime = "SIDEWAYS_MARKET"
        entry_cost = 0.0
        entry_cost_dict: Dict[str, float] = {}
        stop_price = 0.0
        target_price = 0.0
        qty = 0
        requested_qty = 0
        partial_fill = False

        has_exec_cols = use_executable_prices and all(
            c in enriched.columns for c in ("exec_open", "exec_high", "exec_low", "exec_close")
        )
        o_col = "exec_open" if has_exec_cols else "open"
        h_col = "exec_high" if has_exec_cols else "high"
        l_col = "exec_low" if has_exec_cols else "low"
        c_col = "exec_close" if has_exec_cols else "close"

        sig_vals = signals.reindex(enriched.index).fillna(0).to_numpy()
        tgt_vals = (
            pd.to_numeric(target_prices.reindex(enriched.index), errors="coerce").to_numpy(dtype=float)
            if target_prices is not None
            else None
        )
        stp_vals = (
            pd.to_numeric(stop_prices.reindex(enriched.index), errors="coerce").to_numpy(dtype=float)
            if stop_prices is not None
            else None
        )
        avg_turnovers = (enriched[c_col] * enriched["volume"]).rolling(20, min_periods=1).mean().to_numpy()
        causal_regimes = (
            enriched["causal_regime"]
            if "causal_regime" in enriched.columns
            else QuantitativeRegimeDetector.classify_causal_regime_series(enriched)
        )
        o_arr = enriched[o_col].to_numpy(dtype=float)
        h_arr = enriched[h_col].to_numpy(dtype=float)
        l_arr = enriched[l_col].to_numpy(dtype=float)
        c_arr = enriched[c_col].to_numpy(dtype=float)
        close_adj_arr = enriched["close"].to_numpy(dtype=float)
        vol_arr = (
            pd.to_numeric(enriched["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "volume" in enriched.columns
            else np.zeros(len(enriched), dtype=float)
        )
        atr_arr = (
            pd.to_numeric(enriched["atr_14"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "atr_14" in enriched.columns
            else np.zeros(len(enriched), dtype=float)
        )
        split_arr = (
            pd.to_numeric(enriched["split_factor"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if (has_exec_cols and "split_factor" in enriched.columns)
            else None
        )
        regime_arr = causal_regimes.astype(str).to_numpy()
        ts_arr = [str(ts) for ts in enriched.index]

        start_idx = 25
        for i in range(start_idx, len(enriched)):
            ts_str = ts_arr[i]
            bar_vol = float(vol_arr[i])
            prev_close_exec = float(c_arr[i - 1]) if i > 0 else 0.0
            bar_open_cur = float(o_arr[i])
            bar_high_cur = float(h_arr[i])
            bar_low_cur = float(l_arr[i])
            bar_close_cur = float(c_arr[i])

            # Corporate-action split adjustment for open position in executable-price mode
            if in_pos and split_arr is not None:
                sf = float(split_arr[i])
                if sf > 0 and sf != 1.0:
                    entry_price /= sf
                    stop_price /= sf
                    target_price /= sf
                    qty = max(1, int(round(qty * sf)))

            # Trading halt / circuit-limit lock detection
            is_halted = bar_vol <= 0
            is_circuit_locked = False
            if circuit_limit_pct is not None and circuit_limit_pct > 0 and prev_close_exec > 0:
                if abs(bar_close_cur - prev_close_exec) / prev_close_exec >= (circuit_limit_pct * 0.99) and bar_high_cur == bar_low_cur:
                    is_circuit_locked = True

            # Use prior-bar average turnover when sizing at bar i open to prevent bar-close lookahead
            turn_idx = i - 1 if execute_next_open else i
            bar_turnover = float(avg_turnovers[turn_idx]) if 0 <= turn_idx < len(avg_turnovers) and np.isfinite(avg_turnovers[turn_idx]) else 50_000_000.0

            opened_this_bar = False
            if not in_pos and not is_halted and not is_circuit_locked:
                # Zero lookahead: signal evaluated at bar i-1 executes at bar i open (or bar i if same-bar disabled)
                sig_idx = i - 1 if execute_next_open else i
                sig_dir = int(sig_vals[sig_idx])
                atr = float(atr_arr[sig_idx])
                if has_exec_cols and close_adj_arr[sig_idx] > 0:
                    atr = atr * (float(c_arr[sig_idx]) / float(close_adj_arr[sig_idx]))
                if sig_dir != 0 and atr > 0:
                    side = "BUY" if sig_dir > 0 else "SELL"
                    raw_entry = bar_open_cur if execute_next_open else bar_close_cur
                    if raw_entry <= 0:
                        equity_curve.append(capital)
                        continue
                    tentative_stop = raw_entry - atr_stop_mult * atr if side == "BUY" else raw_entry + atr_stop_mult * atr
                    if stp_vals is not None:
                        own_stop = float(stp_vals[sig_idx]) if np.isfinite(stp_vals[sig_idx]) else 0.0
                        if own_stop > 0 and ((side == "BUY" and own_stop < raw_entry) or (side == "SELL" and own_stop > raw_entry)):
                            tentative_stop = own_stop
                    risk_per_share = max(abs(raw_entry - tentative_stop), 0.01)
                    requested_qty = min(int((capital * 0.01) // risk_per_share), int((capital * 0.2) // max(raw_entry, 1.0)))
                    qty = requested_qty
                    partial_fill = False
                    if max_volume_participation is not None and max_volume_participation > 0:
                        prior_vol = float(vol_arr[sig_idx])
                        if prior_vol > 0:
                            vol_cap = max(1, int(prior_vol * max_volume_participation))
                            if qty > vol_cap:
                                qty = vol_cap
                                partial_fill = True
                    if qty > 0:
                        leg_in = cost_calc.calculate_leg(
                            side=side,
                            gross_price=raw_entry,
                            quantity=qty,
                            avg_bar_turnover_inr=bar_turnover,
                            is_opening=True,
                            mode=trade_mode,
                        )
                        entry_price = raw_entry
                        entry_cost = leg_in.total_cost_inr
                        entry_cost_dict = leg_in.to_dict()
                        stop_price = tentative_stop
                        target_price = (
                            raw_entry * (1.0 + target_return_pct)
                            if side == "BUY"
                            else raw_entry * (1.0 - target_return_pct)
                        )
                        # A per-trade target from the risk plan overrides the fixed percentage,
                        # but only when it is on the profitable side of the actual fill.
                        if tgt_vals is not None:
                            own_target = float(tgt_vals[sig_idx]) if np.isfinite(tgt_vals[sig_idx]) else 0.0
                            if own_target > 0 and (
                                (side == "BUY" and own_target > raw_entry)
                                or (side == "SELL" and own_target < raw_entry)
                            ):
                                target_price = own_target
                        in_pos = True
                        opened_this_bar = True
                        entry_idx = i
                        entry_time = ts_str
                        entry_regime = str(regime_arr[sig_idx])

            # Evaluate stops/targets even on entry bar when entering at bar open (not on close-entry)
            if in_pos and (not opened_this_bar or execute_next_open) and not is_halted and not is_circuit_locked:
                exit_raw = None
                exit_reason = ""
                gap_stop = False
                bar_open = bar_open_cur
                bar_high = bar_high_cur
                bar_low = bar_low_cur
                bar_close = bar_close_cur

                if side == "BUY":
                    if not opened_this_bar and bar_open <= stop_price:
                        exit_raw = bar_open
                        exit_reason = "GAP_THROUGH_STOP"
                        gap_stop = True
                    elif bar_low <= stop_price:
                        exit_raw = stop_price
                        exit_reason = "STOP_LOSS"
                    elif bar_high >= target_price:
                        exit_raw = target_price
                        exit_reason = "TARGET_HIT"
                else:
                    if not opened_this_bar and bar_open >= stop_price:
                        exit_raw = bar_open
                        exit_reason = "GAP_THROUGH_STOP"
                        gap_stop = True
                    elif bar_high >= stop_price:
                        exit_raw = stop_price
                        exit_reason = "STOP_LOSS"
                    elif bar_low <= target_price:
                        exit_raw = target_price
                        exit_reason = "TARGET_HIT"

                if exit_raw is None and (i - entry_idx) >= max_holding_bars:
                    exit_raw = bar_close
                    exit_reason = "TIME_STOP"

                if exit_raw is None and trailing_atr_mult is not None and trailing_atr_mult > 0:
                    cur_atr = float(atr_arr[i])
                    if has_exec_cols and close_adj_arr[i] > 0:
                        cur_atr = cur_atr * (bar_close_cur / float(close_adj_arr[i]))
                    if cur_atr > 0:
                        if side == "BUY":
                            stop_price = max(stop_price, bar_high - trailing_atr_mult * cur_atr)
                        else:
                            stop_price = min(stop_price, bar_low + trailing_atr_mult * cur_atr)

                if exit_raw is not None:
                    exit_side = "SELL" if side == "BUY" else "BUY"
                    leg_out = cost_calc.calculate_leg(
                        side=exit_side,
                        gross_price=exit_raw,
                        quantity=qty,
                        avg_bar_turnover_inr=bar_turnover,
                        is_opening=False,
                        mode=trade_mode,
                    )
                    gross_pnl = (exit_raw - entry_price) * qty if side == "BUY" else (entry_price - exit_raw) * qty
                    total_cost = entry_cost + leg_out.total_cost_inr
                    net_pnl = gross_pnl - total_cost
                    notional_base = max(entry_price * qty, 1.0)
                    ret_pct = (net_pnl / notional_base) * 100.0
                    capital += net_pnl

                    out_dict = leg_out.to_dict()
                    combined_costs = {
                        k: round(entry_cost_dict.get(k, 0.0) + out_dict.get(k, 0.0), 2)
                        for k in out_dict
                    }

                    trades.append(
                        SimulatedTrade(
                            side=side,
                            entry_time=entry_time,
                            exit_time=ts_str,
                            entry_price=round(entry_price, 2),
                            exit_price=round(exit_raw, 2),
                            quantity=qty,
                            pnl=round(net_pnl, 2),
                            return_pct=round(ret_pct, 2),
                            exit_reason=exit_reason,
                            strategy_name=strategy_name,
                            regime=entry_regime,
                            gross_pnl=round(gross_pnl, 2),
                            execution_cost_inr=round(total_cost, 2),
                            holding_bars=max(1, i - entry_idx),
                            gap_through_stop=gap_stop,
                            cost_breakdown=combined_costs,
                            partial_fill=partial_fill,
                            requested_quantity=requested_qty,
                        )
                    )
                    in_pos = False
            equity_curve.append(capital)

        eq_arr = np.asarray(equity_curve, dtype=float)
        running_max = np.maximum.accumulate(eq_arr)
        drawdowns = ((running_max - eq_arr) / np.where(running_max > 0, running_max, 1.0)) * 100.0
        max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0
        eq_returns = pd.Series(eq_arr).pct_change().dropna()
        gross_sum = sum(t.gross_pnl for t in trades)
        total_costs = sum(t.execution_cost_inr for t in trades)
        cost_agg: Dict[str, float] = {}
        for t in trades:
            for k, v in t.cost_breakdown.items():
                cost_agg[k] = round(cost_agg.get(k, 0.0) + v, 2)

        return {
            "total_trades": len(trades),
            "trades": trades,
            "equity_returns": eq_returns,
            "max_drawdown_pct": round(max_dd, 2),
            "total_return_pct": round(((capital / initial_capital) - 1.0) * 100.0, 2),
            "gross_return_pct": round((gross_sum / initial_capital) * 100.0, 2),
            "total_execution_costs_inr": round(total_costs, 2),
            "cost_breakdown": cost_agg,
        }

    def run_comprehensive_backtest(
        self,
        df: pd.DataFrame,
        symbol: str = "RELIANCE",
        horizon: str = "short_term",
        registry: Optional[StrategyRegistry] = None,
        initial_capital: float = 1_000_000.0,
        cost_config: Optional[ExecutionCostConfig] = None,
    ) -> Dict[str, Any]:
        """Compute complete empirical backtest metrics with monthly, strategy-wise & regime breakdowns."""
        if df is None or len(df) < 50:
            return {
                "bars_evaluated": 0,
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "total_return_pct": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "profit_factor": 0.0,
                "expectancy_pct": 0.0,
                "avg_return_pct": 0.0,
                "avg_loss_pct": 0.0,
                "monthly_performance": [],
                "strategy_performance": [],
                "regime_performance": [],
            }

        enriched = self.technical_engine.compute_dataframe(df)
        tech_sum = self.technical_engine.summarize(enriched)
        pa_sum = PriceActionEngine().analyze(enriched)
        smc_sum = SmartMoneyConceptsEngine().analyze(enriched)
        ict_sum = ICTStrategyEngine().analyze(enriched)
        reg = registry or StrategyRegistry()
        ctx = StrategyContext(
            symbol=symbol.upper(),
            timeframe="1d",
            enriched_df=enriched,
            technical=tech_sum,
            price_action=pa_sum,
            smc=smc_sum,
            ict=ict_sum,
            horizon=horizon,
        )

        # Evaluate all registered strategies for this horizon (equal-weight portfolio scaling)
        strats = reg.list_strategies(horizon=horizon)
        all_trades: List[SimulatedTrade] = []
        strategy_rows: List[Dict[str, Any]] = []
        drawdowns_seen: List[float] = []
        all_eq_rets: List[pd.Series] = []
        active_strat_count = 0

        max_bars_map = {"scalping": 3, "intraday": 4, "short_term": 7, "swing": 20}
        target_map = {"scalping": 0.008, "intraday": 0.015, "short_term": 0.025, "swing": 0.06}

        for strat in strats:
            try:
                sig_series = strat.signal_series(ctx)
            except Exception:
                continue
            sim = self.run_signal_series_backtest(
                enriched=enriched,
                signals=sig_series,
                strategy_name=strat.strategy_name,
                initial_capital=initial_capital,
                target_return_pct=target_map.get(horizon, 0.025),
                max_holding_bars=max_bars_map.get(horizon, 7),
                cost_config=cost_config,
                horizon=horizon,
            )
            tr_list: List[SimulatedTrade] = sim["trades"]
            if tr_list:
                active_strat_count += 1
                all_trades.extend(tr_list)
                drawdowns_seen.append(float(sim["max_drawdown_pct"]))
                all_eq_rets.append(sim["equity_returns"].reset_index(drop=True))
                wins = [t for t in tr_list if t.pnl > 0]
                losses = [abs(t.pnl) for t in tr_list if t.pnl < 0]
                pf = (sum(t.pnl for t in wins) / sum(losses)) if losses else (99.99 if wins else 0.0)
                strategy_rows.append(
                    {
                        "strategy_name": strat.strategy_name,
                        "trades": len(tr_list),
                        "win_rate_pct": round(len(wins) / len(tr_list) * 100.0, 2),
                        "avg_return_pct": round(float(np.mean([t.return_pct for t in tr_list])), 2),
                        "profit_factor": round(float(pf), 2),
                        "total_pnl": round(sum(t.pnl for t in tr_list), 2),
                    }
                )

        # Fallback to baseline EMA momentum if horizon strategies yielded 0 signals on short slice
        if not all_trades:
            base = self.run_ema_momentum_backtest(df, initial_capital=initial_capital)
            all_trades = list(base.get("trades", []))
            for t in all_trades:
                t.strategy_name = "EMA_Momentum"
                t.regime = "MIXED"
            if all_trades:
                strategy_rows.append(
                    {
                        "strategy_name": "EMA_Momentum",
                        "trades": len(all_trades),
                        "win_rate_pct": base["win_rate_pct"],
                        "avg_return_pct": base["avg_return_pct"],
                        "profit_factor": base["profit_factor"],
                        "total_pnl": round(sum(t.pnl for t in all_trades), 2),
                    }
                )

        wins_all = [t for t in all_trades if t.pnl > 0]
        losses_all = [t for t in all_trades if t.pnl < 0]
        win_rets = [t.return_pct for t in wins_all]
        loss_rets = [abs(t.return_pct) for t in losses_all]
        total_trades = len(all_trades)
        win_rate_pct = round(len(wins_all) / total_trades * 100.0, 2) if total_trades else 0.0
        avg_return_pct = round(float(np.mean([t.return_pct for t in all_trades])), 2) if total_trades else 0.0
        avg_winning_trade_pct = round(float(np.mean(win_rets)), 2) if win_rets else 0.0
        avg_loss_pct = round(float(np.mean(loss_rets)), 2) if loss_rets else 0.0
        avg_holding_bars = round(float(np.mean([t.holding_bars for t in all_trades])), 2) if all_trades else 0.0

        # Max consecutive losses
        max_consec_losses = 0
        cur_streak = 0
        for t in sorted(all_trades, key=lambda x: x.exit_time):
            if t.pnl < 0:
                cur_streak += 1
                max_consec_losses = max(max_consec_losses, cur_streak)
            else:
                cur_streak = 0

        expectancy_pct = 0.0
        if total_trades:
            pw = len(wins_all) / total_trades
            aw = float(np.mean(win_rets)) if win_rets else 0.0
            expectancy_pct = round(pw * aw - (1.0 - pw) * avg_loss_pct, 2)

        win_sum = sum(t.pnl for t in wins_all)
        loss_sum = sum(abs(t.pnl) for t in losses_all)
        profit_factor = round(win_sum / loss_sum, 2) if loss_sum > 0 else (99.99 if win_sum > 0 else 0.0)

        # Equal-weight aligned bar-by-bar portfolio equity return series (prevents multi-strategy N-x inflation)
        combined_ret_series = pd.concat(all_eq_rets, axis=1).mean(axis=1) if all_eq_rets else pd.Series(dtype=float)
        sharpe = 0.0
        sortino = 0.0
        if len(combined_ret_series) > 2 and combined_ret_series.std(ddof=1) > 0:
            sharpe = round(float((combined_ret_series.mean() / combined_ret_series.std(ddof=1)) * np.sqrt(252)), 2)
        downside = combined_ret_series[combined_ret_series < 0]
        if len(downside) > 2 and downside.std(ddof=1) > 0:
            sortino = round(float((combined_ret_series.mean() / downside.std(ddof=1)) * np.sqrt(252)), 2)

        max_dd_val = round(max(drawdowns_seen), 2) if drawdowns_seen else 0.0
        divisor = max(1, active_strat_count)
        net_pnl = sum(t.pnl for t in all_trades)
        gross_pnl_sum = sum(t.gross_pnl for t in all_trades)
        total_exec_costs = sum(t.execution_cost_inr for t in all_trades)
        total_return_pct = round(((net_pnl / divisor) / initial_capital) * 100.0, 2) if initial_capital > 0 else 0.0
        gross_return_pct = round(((gross_pnl_sum / divisor) / initial_capital) * 100.0, 2) if initial_capital > 0 else 0.0
        years = max(len(enriched) / 252.0, 0.25)
        cagr_approx = total_return_pct / years
        calmar_ratio = round(cagr_approx / max_dd_val, 2) if max_dd_val > 0 else 0.0

        cost_agg: Dict[str, float] = {}
        for t in all_trades:
            for k, v in t.cost_breakdown.items():
                cost_agg[k] = round(cost_agg.get(k, 0.0) + v, 2)

        # Monthly performance grouping
        monthly_map: Dict[str, List[SimulatedTrade]] = {}
        for t in all_trades:
            month_key = t.exit_time[:7]
            monthly_map.setdefault(month_key, []).append(t)
        monthly_performance = [
            {
                "month": m,
                "trades": len(ts),
                "win_rate_pct": round(sum(1 for t in ts if t.pnl > 0) / len(ts) * 100.0, 2),
                "return_pct": round(sum(t.return_pct for t in ts), 2),
                "pnl": round(sum(t.pnl for t in ts), 2),
            }
            for m, ts in sorted(monthly_map.items())
        ]

        # Regime performance grouping (unified causal 8-regime model)
        regime_performance = self.summarize_by_regime(all_trades)

        return {
            "bars_evaluated": int(len(enriched)),
            "total_trades": total_trades,
            "independent_trades": total_trades,
            "win_rate_pct": win_rate_pct,
            "total_return_pct": total_return_pct,
            "gross_return_pct": gross_return_pct,
            "total_execution_costs_inr": round(total_exec_costs, 2),
            "cost_breakdown": cost_agg,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar_ratio,
            "max_drawdown_pct": max_dd_val,
            "profit_factor": profit_factor,
            "expectancy_pct": expectancy_pct,
            "avg_return_pct": avg_return_pct,
            "avg_winning_trade_pct": avg_winning_trade_pct,
            "avg_loss_pct": avg_loss_pct,
            "avg_holding_bars": avg_holding_bars,
            "max_consecutive_losses": max_consec_losses,
            "gap_through_stop_count": sum(1 for t in all_trades if t.gap_through_stop),
            "monthly_performance": monthly_performance,
            "strategy_performance": sorted(strategy_rows, key=lambda x: x["total_pnl"], reverse=True),
            "regime_performance": regime_performance,
        }
