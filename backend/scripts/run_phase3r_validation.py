"""Phase 3R Pre-Registered Validation Runner: Regime-Filtered & Trailing-Exit Swing Strategies."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade
from scripts.run_phase3_swing_validation import (
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    _allocate_portfolio_slots,
    _benchmark_metrics,
    _load_universe_data,
    _summarize_portfolio,
)

IST = ZoneInfo("Asia/Kolkata")
OUT_LOG = ROOT_DIR / "docs" / "phase3r_experiment_log.json"
OUT_MD = ROOT_DIR / "docs" / "phase3r_validation_report.md"


def _bench_regime_series(bench_df: pd.DataFrame) -> pd.DataFrame:
    b = bench_df.copy()
    b["sma_50"] = b["close"].rolling(50, min_periods=20).mean()
    b["sma_200"] = b["close"].rolling(200, min_periods=60).mean()
    b["bull_200"] = b["close"] > b["sma_200"]
    b["bull_50_200"] = (b["close"] > b["sma_200"]) & (b["sma_50"] > b["sma_200"])
    return b


def _run_trailing_donchian(
    bench_reg: pd.DataFrame,
    enriched_map: Dict[str, pd.DataFrame],
    bt: BacktestingEngine,
    cost_cfg: ExecutionCostConfig,
    lookback: int,
    rel_vol_min: float,
    trail_atr: float,
    bench_mode: str,
) -> List[Tuple[str, SimulatedTrade]]:
    reg_col = "bull_50_200" if bench_mode == "SMA50>200" else "bull_200"
    bench_ok = bench_reg[reg_col]
    col = f"donchian_upper_{lookback}"
    all_trades: List[Tuple[str, SimulatedTrade]] = []

    for sym, enr in enriched_map.items():
        b_ok = bench_ok.reindex(enr.index, method="ffill").fillna(False)
        prev_u = enr[col].shift(1)
        sigs = pd.Series(
            np.where(
                b_ok
                & (enr["close"] > prev_u)
                & (enr["close"].shift(1) <= prev_u.shift(1))
                & (enr["close"] > enr["sma_200"])
                & (enr["relative_volume"] >= rel_vol_min),
                1,
                0,
            ),
            index=enr.index,
        )
        sim = bt.run_signal_series_backtest(
            enriched=enr,
            signals=sigs,
            strategy_name=f"R_DONCHIAN_{lookback}",
            target_return_pct=5.0,  # uncapped (500%) so trailing stop / max_hold governs exit
            atr_stop_mult=2.5,
            max_holding_bars=90,
            cost_config=cost_cfg,
            horizon="swing",
            execute_next_open=True,
            max_volume_participation=0.05,
            use_executable_prices=True,
            trailing_atr_mult=trail_atr,
        )
        for tr in sim["trades"]:
            all_trades.append((sym, tr))
    return all_trades


def _run_xsec_rs_portfolio(
    bench_reg: pd.DataFrame,
    enriched_map: Dict[str, pd.DataFrame],
    cost_cfg: ExecutionCostConfig,
    rebalance_days: int,
    top_n: int,
    exit_rank: int,
    lookback: int,
    exit_on_bear: bool,
    start_date: str,
    end_date: str,
    initial_capital: float = 1_000_000.0,
) -> List[Tuple[str, SimulatedTrade]]:
    """Strictly causal cross-sectional Top-N RS portfolio simulator (signal at t close -> fill at t+1 open)."""
    dates = bench_reg.index
    date_strs = dates.strftime("%Y-%m-%d")
    mask = (date_strs >= start_date) & (date_strs <= end_date)
    win_indices = np.flatnonzero(mask)
    if len(win_indices) < 10:
        return []

    cost_calc = ExecutionCostCalculator(cost_cfg)
    # Pre-align close, exec_open, exec_close, sma_50, sma_200, vol, score per symbol
    syms = sorted(enriched_map.keys())
    scores: Dict[str, pd.Series] = {}
    closes: Dict[str, pd.Series] = {}
    exec_opens: Dict[str, pd.Series] = {}
    exec_closes: Dict[str, pd.Series] = {}
    sma50s: Dict[str, pd.Series] = {}
    sma200s: Dict[str, pd.Series] = {}
    vols: Dict[str, pd.Series] = {}

    for sym in syms:
        enr = enriched_map[sym]
        ret_lb = enr["close"].pct_change(lookback)
        vol20 = enr["close"].pct_change().rolling(20, min_periods=10).std().replace(0.0, np.nan)
        scores[sym] = (ret_lb / vol20).reindex(dates)
        closes[sym] = enr["close"].reindex(dates)
        exec_opens[sym] = enr["exec_open"].reindex(dates)
        exec_closes[sym] = enr["exec_close"].reindex(dates)
        sma50s[sym] = enr["sma_50"].reindex(dates)
        sma200s[sym] = enr["sma_200"].reindex(dates)
        vols[sym] = enr["volume"].reindex(dates).fillna(0.0)

    score_mat = pd.DataFrame(scores, index=dates)
    close_mat = pd.DataFrame(closes, index=dates)
    eopen_mat = pd.DataFrame(exec_opens, index=dates)
    eclose_mat = pd.DataFrame(exec_closes, index=dates)
    sma50_mat = pd.DataFrame(sma50s, index=dates)
    sma200_mat = pd.DataFrame(sma200s, index=dates)
    vol_mat = pd.DataFrame(vols, index=dates)

    # Active positions: sym -> dict
    positions: Dict[str, Dict[str, Any]] = {}
    trades: List[Tuple[str, SimulatedTrade]] = []
    capital = initial_capital
    cash = initial_capital

    for step_idx in range(len(win_indices) - 1):
        sig_i = int(win_indices[step_idx])
        fill_i = int(win_indices[step_idx + 1])
        is_rebal = (step_idx % rebalance_days == 0)
        is_last = (step_idx == len(win_indices) - 2)
        if not is_rebal and not is_last:
            continue

        bull_mkt = bool(bench_reg["bull_200"].iloc[sig_i])
        sc_row = score_mat.iloc[sig_i]
        c_row = close_mat.iloc[sig_i]
        s50_row = sma50_mat.iloc[sig_i]
        s200_row = sma200_mat.iloc[sig_i]

        eligible = (c_row > s200_row) & (c_row > s50_row) & sc_row.notna()
        ranked_syms = list(sc_row[eligible].sort_values(ascending=False).index)
        rank_map = {s: idx + 1 for idx, s in enumerate(ranked_syms)}

        # Determine exits at fill_i open
        to_exit: List[str] = []
        for sym in list(positions.keys()):
            if is_last:
                to_exit.append(sym)
            elif exit_on_bear and not bull_mkt:
                to_exit.append(sym)
            elif sym not in rank_map or rank_map[sym] > exit_rank:
                to_exit.append(sym)

        fill_ts = str(dates[fill_i])
        for sym in to_exit:
            pos = positions.pop(sym)
            px = float(eopen_mat.iloc[fill_i][sym])
            if not np.isfinite(px) or px <= 0:
                px = float(eclose_mat.iloc[sig_i][sym])
            qty = pos["qty"]
            turn = float(eclose_mat.iloc[sig_i][sym] * vol_mat.iloc[sig_i][sym])
            leg_out = cost_calc.calculate_leg("SELL", px, qty, avg_bar_turnover_inr=max(turn, 100_000.0), is_opening=False, mode="DELIVERY")
            gross = (px - pos["entry_price"]) * qty
            tot_cost = pos["entry_cost"] + leg_out.total_cost_inr
            net = gross - tot_cost
            capital += net
            cash += px * qty - leg_out.total_cost_inr
            ret_pct = (net / max(pos["entry_price"] * qty, 1.0)) * 100.0
            trades.append(
                (
                    sym,
                    SimulatedTrade(
                        side="BUY",
                        entry_time=pos["entry_time"],
                        exit_time=fill_ts,
                        entry_price=round(pos["entry_price"], 2),
                        exit_price=round(px, 2),
                        quantity=qty,
                        pnl=round(net, 2),
                        return_pct=round(ret_pct, 2),
                        exit_reason="END_OF_WINDOW" if is_last else "REBALANCE_EXIT",
                        strategy_name="R_XSEC_RS",
                        regime="BULL_INDEX" if bull_mkt else "BEAR_INDEX",
                        gross_pnl=round(gross, 2),
                        execution_cost_inr=round(tot_cost, 2),
                        holding_bars=max(1, fill_i - pos["entry_idx"]),
                    ),
                )
            )

        # Enter new top_n leaders if bull market and not last bar
        if bull_mkt and not is_last:
            open_slots = top_n - len(positions)
            for sym in ranked_syms:
                if open_slots <= 0:
                    break
                if sym in positions:
                    continue
                px = float(eopen_mat.iloc[fill_i][sym])
                v = float(vol_mat.iloc[fill_i][sym])
                if not np.isfinite(px) or px <= 0 or v <= 0:
                    continue
                slot_cap = min(capital / top_n, max(0.0, cash))
                qty = int(slot_cap // px)
                vol_cap = max(1, int(float(vol_mat.iloc[sig_i][sym]) * 0.05))
                qty = min(qty, vol_cap)
                if qty <= 0:
                    continue
                turn = float(eclose_mat.iloc[sig_i][sym] * vol_mat.iloc[sig_i][sym])
                leg_in = cost_calc.calculate_leg("BUY", px, qty, avg_bar_turnover_inr=max(turn, 100_000.0), is_opening=True, mode="DELIVERY")
                while qty > 0 and (px * qty + leg_in.total_cost_inr) > cash:
                    qty -= 1
                    if qty > 0:
                        leg_in = cost_calc.calculate_leg("BUY", px, qty, avg_bar_turnover_inr=max(turn, 100_000.0), is_opening=True, mode="DELIVERY")
                if qty <= 0:
                    continue
                cash -= px * qty + leg_in.total_cost_inr
                positions[sym] = {
                    "entry_price": px,
                    "qty": qty,
                    "entry_cost": leg_in.total_cost_inr,
                    "entry_time": fill_ts,
                    "entry_idx": fill_i,
                }
                open_slots -= 1

    return trades


def _evaluate_variant(
    vid: str,
    family: str,
    params: Dict[str, Any],
    train_port: List[Tuple[str, SimulatedTrade]],
    val_port: List[Tuple[str, SimulatedTrade]],
    test_port: List[Tuple[str, SimulatedTrade]],
    oos_port: List[Tuple[str, SimulatedTrade]],
    pnl_scale: float = 0.5,
) -> Dict[str, Any]:
    m_train = _summarize_portfolio(train_port, pnl_scale=pnl_scale)
    m_val = _summarize_portfolio(val_port, pnl_scale=pnl_scale)
    m_test = _summarize_portfolio(test_port, pnl_scale=pnl_scale)
    m_oos = _summarize_portfolio(oos_port, pnl_scale=pnl_scale)

    fail_reasons: List[str] = []
    if m_oos["trades"] < 100:
        fail_reasons.append(f"OOS trades {m_oos['trades']} < 100")
    if m_oos["profit_factor"] <= 1.30:
        fail_reasons.append(f"OOS PF {m_oos['profit_factor']:.2f} <= 1.30")
    if m_oos["expectancy_pct"] <= 0.0:
        fail_reasons.append(f"OOS expectancy {m_oos['expectancy_pct']:+.4f}% <= 0")
    if m_train["expectancy_pct"] <= 0.0:
        fail_reasons.append(f"Train expectancy {m_train['expectancy_pct']:+.4f}% <= 0")
    if m_val["expectancy_pct"] <= 0.0:
        fail_reasons.append(f"Validation expectancy {m_val['expectancy_pct']:+.4f}% <= 0")
    if m_test["expectancy_pct"] <= 0.0:
        fail_reasons.append(f"Final Test expectancy {m_test['expectancy_pct']:+.4f}% <= 0")
    if m_oos["max_drawdown_pct"] > 20.0:
        fail_reasons.append(f"OOS max DD {m_oos['max_drawdown_pct']:.2f}% > 20%")
    if m_oos["expectancy_ci_95"][0] <= 0.0:
        fail_reasons.append(f"95% CI lower bound {m_oos['expectancy_ci_95'][0]:+.4f}% <= 0")

    return {
        "variant_id": vid,
        "family": family,
        "params": params,
        "train": m_train,
        "validation": m_val,
        "test": m_test,
        "oos_combined": m_oos,
        "accepted": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }


def run_all() -> Dict[str, Any]:
    bench_df, enriched_map = _load_universe_data()
    bench_reg = _bench_regime_series(bench_df)
    bt = BacktestingEngine()
    cost_cfg = ExecutionCostConfig(mode="DELIVERY")

    bench_splits = {
        "train": _benchmark_metrics(bench_df, TRAIN_START, TRAIN_END),
        "validation": _benchmark_metrics(bench_df, VAL_START, VAL_END),
        "test": _benchmark_metrics(bench_df, TEST_START, TEST_END),
        "oos_combined": _benchmark_metrics(bench_df, VAL_START, TEST_END),
    }

    results: List[Dict[str, Any]] = []

    # Family A: Regime-Filtered Trailing Donchian
    family_a = [
        ("R_DONCHIAN_20_TRAIL_3", 20, 1.2, 3.0, "SMA200"),
        ("R_DONCHIAN_55_TRAIL_3", 55, 1.2, 3.0, "SMA200"),
        ("R_DONCHIAN_55_TRAIL_35", 55, 1.3, 3.5, "SMA200"),
        ("R_DONCHIAN_55_TRAIL_4", 55, 1.2, 4.0, "SMA50>200"),
    ]
    for vid, lb, rv, tr_m, b_mode in family_a:
        all_tr = _run_trailing_donchian(bench_reg, enriched_map, bt, cost_cfg, lb, rv, tr_m, b_mode)

        def _in_w(tr: SimulatedTrade, s: str, e: str) -> bool:
            return s <= tr.entry_time[:10] <= e and tr.exit_time[:10] <= e

        tr_p = _allocate_portfolio_slots([(s, t) for s, t in all_tr if _in_w(t, TRAIN_START, TRAIN_END)])
        va_p = _allocate_portfolio_slots([(s, t) for s, t in all_tr if _in_w(t, VAL_START, VAL_END)])
        te_p = _allocate_portfolio_slots([(s, t) for s, t in all_tr if _in_w(t, TEST_START, TEST_END)])
        oo_p = _allocate_portfolio_slots([(s, t) for s, t in all_tr if _in_w(t, VAL_START, TEST_END)])
        results.append(
            _evaluate_variant(
                vid,
                "Trailing_Donchian_Regime",
                {"lookback": lb, "rel_vol_min": rv, "trail_atr_mult": tr_m, "bench_filter": b_mode},
                tr_p, va_p, te_p, oo_p,
            )
        )

    # Family B: Regime-Filtered Cross-Sectional Top-10 RS
    family_b = [
        ("R_XSEC_RS_BIWEEKLY_V1", 10, 10, 20, 63, True),
        ("R_XSEC_RS_MONTHLY_V2", 21, 10, 20, 63, True),
        ("R_XSEC_RS_MONTHLY_V3", 21, 10, 15, 126, True),
        ("R_XSEC_RS_MONTHLY_CONT_V4", 21, 10, 20, 126, False),
    ]
    for vid, reb, top_n, ex_r, lb, ex_bear in family_b:
        tr_p = _run_xsec_rs_portfolio(bench_reg, enriched_map, cost_cfg, reb, top_n, ex_r, lb, ex_bear, TRAIN_START, TRAIN_END)
        va_p = _run_xsec_rs_portfolio(bench_reg, enriched_map, cost_cfg, reb, top_n, ex_r, lb, ex_bear, VAL_START, VAL_END)
        te_p = _run_xsec_rs_portfolio(bench_reg, enriched_map, cost_cfg, reb, top_n, ex_r, lb, ex_bear, TEST_START, TEST_END)
        oo_p = _run_xsec_rs_portfolio(bench_reg, enriched_map, cost_cfg, reb, top_n, ex_r, lb, ex_bear, VAL_START, TEST_END)
        results.append(
            _evaluate_variant(
                vid,
                "Cross_Sectional_RS",
                {"rebalance_days": reb, "top_n": top_n, "exit_rank": ex_r, "lookback": lb, "exit_on_bear": ex_bear},
                tr_p, va_p, te_p, oo_p,
                pnl_scale=1.0,
            )
        )

    payload = {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "universe_size": len(enriched_map),
        "benchmark_nifty500": bench_splits,
        "variants": results,
    }
    OUT_LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    passed = [r for r in results if r["accepted"]]
    lines = [
        "# Phase 3R — Regime-Filtered & Trailing-Exit Validation Report",
        "",
        f"- **Generated:** `{payload['generated_at']}`",
        f"- **Universe:** `{len(enriched_map)}` `PASS` Nifty 500 equities (`>= 1,150` bars; active-survivor universe, long-only NSE delivery)",
        f"- **Benchmark (`NIFTY500`):** Train `{bench_splits['train']['return_pct']:+.2f}%` | Val `{bench_splits['validation']['return_pct']:+.2f}%` | Test `{bench_splits['test']['return_pct']:+.2f}%` | OOS Combined `{bench_splits['oos_combined']['return_pct']:+.2f}%`",
        "",
        "| Variant | Family | Train Exp% | Val Exp% | Test Exp% | OOS Trades | OOS Win% | OOS PF | OOS Exp% (95% CI) | OOS Net% | OOS DD% | Sharpe | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        t, v, ts, o = r["train"], r["validation"], r["test"], r["oos_combined"]
        ci = o["expectancy_ci_95"]
        st = "PASS" if r["accepted"] else "FAIL"
        lines.append(
            f"| {r['variant_id']} | {r['family']} | {t['expectancy_pct']:+.2f}% | {v['expectancy_pct']:+.2f}% | {ts['expectancy_pct']:+.2f}% | {o['trades']} | {o['win_rate_pct']:.1f}% | {o['profit_factor']:.2f} | {o['expectancy_pct']:+.2f}% [{ci[0]:+.2f}, {ci[1]:+.2f}] | {o['net_return_pct']:+.2f}% | {o['max_drawdown_pct']:.2f}% | {o['sharpe_ratio']:.2f} | {st} |"
        )
    lines.extend(["", "## Acceptance Verdict", ""])
    if passed:
        lines.append("**Passed Phase 3R:** " + ", ".join(r["variant_id"] for r in passed))
    else:
        lines.append("**No Phase 3R variant passed all acceptance criteria.**")
    lines.extend(["", "## Failure Reasons", ""])
    for r in results:
        lines.append(f"- **{r['variant_id']}** (`{'PASS' if r['accepted'] else 'FAIL'}`): {'; '.join(r['fail_reasons']) or 'All gates passed.'}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_all()
    print("Phase 3R Passed:", [v["variant_id"] for v in res["variants"] if v["accepted"]])
