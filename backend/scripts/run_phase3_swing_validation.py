"""Phase 3 Pre-Registered Swing Strategy Validation Runner (3 Strategies, 12 Variants).

Tests ONLY:
1. Relative Strength vs Nifty 500 (4 variants)
2. 50 DMA Pullback (4 variants)
3. Donchian Breakout 20d & 55d (4 variants)

Uses 5-year validated Nifty 500 data (`backend/data/historical_5y_ohlcv.sqlite`),
causal next-open execution (`BacktestingEngine`), split-unadjusted executable prices,
Indian delivery transaction costs, chronological 60/20/20 splits with 20-day embargoes,
and a 10-slot portfolio allocator.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.backtesting.costs import ExecutionCostConfig
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.technical.indicators import TechnicalAnalysisEngine

IST = ZoneInfo("Asia/Kolkata")
DB_PATH = BACKEND_DIR / "data" / "historical_5y_ohlcv.sqlite"
OUT_LOG = ROOT_DIR / "docs" / "phase3_experiment_log.json"
OUT_MD = ROOT_DIR / "docs" / "phase3_swing_validation_report.md"

# Chronological 60% / 20% / 20% splits with 20-trading-day embargoes
TRAIN_START, TRAIN_END = "2021-12-17", "2024-12-20"
VAL_START, VAL_END = "2025-01-20", "2025-12-24"
TEST_START, TEST_END = "2026-01-26", "2026-12-24"


@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    family: str
    params: Dict[str, Any]
    atr_stop_mult: float
    target_pct: float
    max_hold: int
    builder: Callable[[pd.DataFrame, Dict[str, Any]], pd.Series]


def build_rs_signals(df: pd.DataFrame, params: Dict[str, Any]) -> pd.Series:
    """Strategy 1: Relative Strength vs Nifty 500 (strictly causal)."""
    rs_min = float(params["rs_20_min"])
    rel_vol = float(params["rel_vol_min"])
    req_sma200 = bool(params.get("require_sma200", False))

    cond = (
        (df["rs_vs_nifty_roc_20"] >= rs_min)
        & (df["rs_vs_nifty_roc_10"] > 0.0)
        & (df["close"] > df["ema_50"])
        & (df["ema_20"] > df["ema_50"])
        & (df["rsi_14"] >= 50.0)
        & (df["rsi_14"] <= 72.0)
        & (df["relative_volume"] >= rel_vol)
    )
    if req_sma200:
        cond = cond & (df["close"] > df["sma_200"])
    return pd.Series(np.where(cond, 1, 0), index=df.index)


def build_50dma_pullback_signals(df: pd.DataFrame, params: Dict[str, Any]) -> pd.Series:
    """Strategy 2: 50 DMA Pullback in established uptrend (strictly causal)."""
    band = float(params["band_pct"])
    rel_vol = float(params["rel_vol_min"])

    uptrend = (df["close"] > df["sma_200"]) & (df["sma_50"] > df["sma_200"]) & (df["sma_50_slope_pct"] > 0.0)
    near_50 = (df["low"].rolling(3, min_periods=1).min() <= df["sma_50"] * (1.0 + band)) & (
        df["close"].shift(1) <= df["sma_50"] * (1.0 + band * 1.5)
    )
    confirm_candle = (
        (df["close"] > df["open"])
        & (df["close"] > df["sma_50"])
        & ((df["close"] > df["high"].shift(1)) | (df["close"] > df["close"].shift(1)))
    )
    cond = uptrend & near_50 & confirm_candle & (df["relative_volume"] >= rel_vol)
    return pd.Series(np.where(cond, 1, 0), index=df.index)


def build_donchian_signals(df: pd.DataFrame, params: Dict[str, Any]) -> pd.Series:
    """Strategy 3: Donchian Breakout (20d or 55d; strictly excludes current bar via .shift(1))."""
    lookback = int(params["lookback"])
    rel_vol = float(params["rel_vol_min"])
    col = f"donchian_upper_{lookback}"
    prev_upper = df[col].shift(1)
    cond = (
        (df["close"] > prev_upper)
        & (df["close"].shift(1) <= prev_upper.shift(1))
        & (df["close"] > df["sma_200"])
        & (df["relative_volume"] >= rel_vol)
    )
    return pd.Series(np.where(cond, 1, 0), index=df.index)


PRE_REGISTERED_VARIANTS: List[VariantSpec] = [
    # Strategy 1: Relative Strength vs Nifty 500
    VariantSpec("RS_CORE_V1", "Relative_Strength", {"rs_20_min": 2.0, "rel_vol_min": 1.0, "require_sma200": False}, 2.0, 0.08, 20, build_rs_signals),
    VariantSpec("RS_MOM_V2", "Relative_Strength", {"rs_20_min": 4.0, "rel_vol_min": 1.2, "require_sma200": False}, 2.0, 0.10, 25, build_rs_signals),
    VariantSpec("RS_VOL_V3", "Relative_Strength", {"rs_20_min": 3.0, "rel_vol_min": 1.5, "require_sma200": False}, 2.2, 0.09, 20, build_rs_signals),
    VariantSpec("RS_TREND_V4", "Relative_Strength", {"rs_20_min": 2.0, "rel_vol_min": 1.2, "require_sma200": True}, 2.5, 0.12, 30, build_rs_signals),
    # Strategy 2: 50 DMA Pullback
    VariantSpec("DMA50_PB_V1", "50DMA_Pullback", {"band_pct": 0.015, "rel_vol_min": 1.0}, 1.8, 0.07, 20, build_50dma_pullback_signals),
    VariantSpec("DMA50_PB_V2", "50DMA_Pullback", {"band_pct": 0.020, "rel_vol_min": 1.2}, 2.0, 0.08, 20, build_50dma_pullback_signals),
    VariantSpec("DMA50_PB_V3", "50DMA_Pullback", {"band_pct": 0.010, "rel_vol_min": 1.3}, 2.0, 0.09, 25, build_50dma_pullback_signals),
    VariantSpec("DMA50_PB_V4", "50DMA_Pullback", {"band_pct": 0.020, "rel_vol_min": 1.0}, 2.2, 0.10, 25, build_50dma_pullback_signals),
    # Strategy 3: Donchian Breakout (20d & 55d)
    VariantSpec("DONCHIAN_20_V1", "Donchian_Breakout", {"lookback": 20, "rel_vol_min": 1.2}, 2.0, 0.08, 20, build_donchian_signals),
    VariantSpec("DONCHIAN_20_VOL_V2", "Donchian_Breakout", {"lookback": 20, "rel_vol_min": 1.5}, 2.2, 0.10, 25, build_donchian_signals),
    VariantSpec("DONCHIAN_55_V1", "Donchian_Breakout", {"lookback": 55, "rel_vol_min": 1.2}, 2.2, 0.10, 30, build_donchian_signals),
    VariantSpec("DONCHIAN_55_VOL_V2", "Donchian_Breakout", {"lookback": 55, "rel_vol_min": 1.5}, 2.5, 0.12, 30, build_donchian_signals),
]


def _load_universe_data(db_path: Path = DB_PATH) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Load NIFTY500 benchmark and all PASS equities (>=1150 bars, excluding TRENT)."""
    with sqlite3.connect(str(db_path)) as conn:
        pass_syms = [
            r[0]
            for r in conn.execute(
                """
                SELECT q.symbol FROM data_quality_report q
                JOIN instruments_meta m ON q.symbol = m.symbol
                WHERE m.instrument_type = 'EQUITY'
                  AND q.quality_status = 'PASS'
                  AND q.observations >= 1150
                  AND q.symbol != 'TRENT'
                ORDER BY q.symbol
                """
            ).fetchall()
        ]
        bench_rows = conn.execute(
            """
            SELECT trade_date, open, high, low, close, volume
            FROM daily_ohlcv_5y WHERE symbol = 'NIFTY500' ORDER BY trade_date
            """
        ).fetchall()
        bench_df = pd.DataFrame(bench_rows, columns=["trade_date", "open", "high", "low", "close", "volume"])
        bench_df.index = pd.to_datetime(bench_df["trade_date"]).dt.tz_localize(IST)
        bench_df = bench_df.drop(columns=["trade_date"])

        eq_rows = conn.execute(
            f"""
            SELECT symbol, trade_date, open, high, low, close, volume,
                   exec_open, exec_high, exec_low, exec_close, split_factor
            FROM daily_ohlcv_5y
            WHERE symbol IN ({','.join('?' for _ in pass_syms)})
            ORDER BY symbol, trade_date
            """,
            pass_syms,
        ).fetchall()

    raw_df = pd.DataFrame(
        eq_rows,
        columns=[
            "symbol", "trade_date", "open", "high", "low", "close", "volume",
            "exec_open", "exec_high", "exec_low", "exec_close", "split_factor",
        ],
    )
    tech = TechnicalAnalysisEngine()
    enriched_map: Dict[str, pd.DataFrame] = {}
    for sym, grp in raw_df.groupby("symbol", sort=True):
        df = grp.drop(columns=["symbol"]).copy()
        df.index = pd.to_datetime(df["trade_date"]).dt.tz_localize(IST)
        df = df.drop(columns=["trade_date"])
        enr = tech.compute_dataframe(df[["open", "high", "low", "close", "volume"]], benchmark_df=bench_df)
        enr["causal_regime"] = QuantitativeRegimeDetector.classify_causal_regime_series(enr)
        for col in ("exec_open", "exec_high", "exec_low", "exec_close", "split_factor"):
            enr[col] = df[col]
        enriched_map[str(sym)] = enr
    return bench_df, enriched_map


def _allocate_portfolio_slots(
    trades_with_sym: List[Tuple[str, SimulatedTrade]],
    max_concurrent: int = 10,
) -> List[Tuple[str, SimulatedTrade]]:
    """Chronological 10-slot portfolio allocator (deterministic order, no overlapping slots > max_concurrent)."""
    ordered = sorted(trades_with_sym, key=lambda x: (x[1].entry_time[:10], x[0]))
    active_exits: List[str] = []
    accepted: List[Tuple[str, SimulatedTrade]] = []
    for sym, tr in ordered:
        entry_d = tr.entry_time[:10]
        exit_d = tr.exit_time[:10]
        active_exits = [d for d in active_exits if d > entry_d]
        if len(active_exits) < max_concurrent:
            active_exits.append(exit_d)
            accepted.append((sym, tr))
    return accepted


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    if len(values) < 5:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    n = len(values)
    for idx in range(n_boot):
        means[idx] = float(np.mean(rng.choice(values, size=n, replace=True)))
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def _summarize_portfolio(
    trades_with_sym: List[Tuple[str, SimulatedTrade]],
    initial_capital: float = 1_000_000.0,
    pnl_scale: float = 0.5,
) -> Dict[str, Any]:
    if not trades_with_sym:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "gross_return_pct": 0.0,
            "net_return_pct": 0.0,
            "expectancy_pct": 0.0,
            "expectancy_ci_95": [0.0, 0.0],
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "top2_profit_share": 0.0,
            "total_costs_inr": 0.0,
        }

    # Scale each trade's PnL when needed (e.g., 0.5 for 20%-capped Phase 3 trades; 1.0 for 10%-slot Family B)
    pnls = np.asarray([tr.pnl * pnl_scale for _, tr in trades_with_sym], dtype=float)
    gross_pnls = np.asarray([tr.gross_pnl * pnl_scale for _, tr in trades_with_sym], dtype=float)
    costs = np.asarray([tr.execution_cost_inr * pnl_scale for _, tr in trades_with_sym], dtype=float)
    rets = np.asarray([tr.return_pct for _, tr in trades_with_sym], dtype=float)

    wins_p = pnls[pnls > 0]
    loss_p = np.abs(pnls[pnls < 0])
    pf = float(np.sum(wins_p) / np.sum(loss_p)) if np.sum(loss_p) > 0 else (99.99 if np.sum(wins_p) > 0 else 0.0)

    pw = float(np.mean(pnls > 0))
    avg_w = float(np.mean(rets[rets > 0])) if np.any(rets > 0) else 0.0
    avg_l = float(np.mean(np.abs(rets[rets < 0]))) if np.any(rets < 0) else 0.0
    expectancy = pw * avg_w - (1.0 - pw) * avg_l
    ci_lo, ci_hi = _bootstrap_ci(rets)

    eq = initial_capital + np.cumsum(pnls)
    eq_full = np.insert(eq, 0, initial_capital)
    peak = np.maximum.accumulate(eq_full)
    dd = ((peak - eq_full) / np.where(peak > 0, peak, 1.0)) * 100.0
    max_dd = float(np.max(dd))

    # Trade-level Sharpe/Sortino annualized by ~trades/year
    std_r = float(np.std(rets, ddof=1)) if len(rets) > 2 else 0.0
    sharpe = float((np.mean(rets) / std_r) * np.sqrt(min(252.0, max(1.0, len(rets))))) if std_r > 0 else 0.0
    down = rets[rets < 0]
    down_std = float(np.std(down, ddof=1)) if len(down) > 2 else 0.0
    sortino = float((np.mean(rets) / down_std) * np.sqrt(min(252.0, max(1.0, len(rets))))) if down_std > 0 else 0.0

    net_sum = float(np.sum(pnls))
    top2_wins = sum(sorted([float(p) for p in pnls if p > 0], reverse=True)[:2])
    top2_share = round(top2_wins / net_sum, 4) if net_sum > 0 else 0.0

    return {
        "trades": len(trades_with_sym),
        "win_rate_pct": round(pw * 100.0, 2),
        "gross_return_pct": round((float(np.sum(gross_pnls)) / initial_capital) * 100.0, 2),
        "net_return_pct": round((net_sum / initial_capital) * 100.0, 2),
        "expectancy_pct": round(expectancy, 4),
        "expectancy_ci_95": [ci_lo, ci_hi],
        "profit_factor": round(min(pf, 99.99), 3),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "top2_profit_share": top2_share,
        "total_costs_inr": round(float(np.sum(costs)), 2),
    }


def _benchmark_metrics(bench_df: pd.DataFrame, start: str, end: str) -> Dict[str, float]:
    dates = bench_df.index.strftime("%Y-%m-%d")
    sub = bench_df[(dates >= start) & (dates <= end)]
    if len(sub) < 2:
        return {"return_pct": 0.0, "max_drawdown_pct": 0.0}
    c = sub["close"].to_numpy(dtype=float)
    ret = (c[-1] / c[0] - 1.0) * 100.0
    peak = np.maximum.accumulate(c)
    dd = float(np.max(((peak - c) / np.where(peak > 0, peak, 1.0)) * 100.0))
    return {"return_pct": round(float(ret), 2), "max_drawdown_pct": round(dd, 2)}


def _group_breakdown(trades_with_sym: List[Tuple[str, SimulatedTrade]], key_fn: Callable[[str, SimulatedTrade], str]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Tuple[str, SimulatedTrade]]] = {}
    for sym, tr in trades_with_sym:
        groups.setdefault(key_fn(sym, tr), []).append((sym, tr))
    rows = []
    for k, grp in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        s = _summarize_portfolio(grp)
        rows.append({"group": k, "trades": s["trades"], "win_rate_pct": s["win_rate_pct"], "pf": s["profit_factor"], "expectancy_pct": s["expectancy_pct"], "net_return_pct": s["net_return_pct"]})
    return rows


def run_all() -> Dict[str, Any]:
    bench_df, enriched_map = _load_universe_data()
    bt = BacktestingEngine()
    cost_cfg = ExecutionCostConfig(mode="DELIVERY")

    bench_splits = {
        "train": _benchmark_metrics(bench_df, TRAIN_START, TRAIN_END),
        "validation": _benchmark_metrics(bench_df, VAL_START, VAL_END),
        "test": _benchmark_metrics(bench_df, TEST_START, TEST_END),
        "oos_combined": _benchmark_metrics(bench_df, VAL_START, TEST_END),
    }

    results: List[Dict[str, Any]] = []
    for spec in PRE_REGISTERED_VARIANTS:
        all_trades: List[Tuple[str, SimulatedTrade]] = []
        for sym, enr in enriched_map.items():
            sigs = spec.builder(enr, spec.params)
            sim = bt.run_signal_series_backtest(
                enriched=enr,
                signals=sigs,
                strategy_name=spec.variant_id,
                target_return_pct=spec.target_pct,
                atr_stop_mult=spec.atr_stop_mult,
                max_holding_bars=spec.max_hold,
                cost_config=cost_cfg,
                horizon="swing",
                execute_next_open=True,
                max_volume_participation=0.05,
                use_executable_prices=True,
            )
            for tr in sim["trades"]:
                all_trades.append((sym, tr))

        def _in_window(tr: SimulatedTrade, start: str, end: str) -> bool:
            ed = tr.entry_time[:10]
            xd = tr.exit_time[:10]
            return start <= ed <= end and xd <= end

        train_port = _allocate_portfolio_slots([(s, t) for s, t in all_trades if _in_window(t, TRAIN_START, TRAIN_END)])
        val_port = _allocate_portfolio_slots([(s, t) for s, t in all_trades if _in_window(t, VAL_START, VAL_END)])
        test_port = _allocate_portfolio_slots([(s, t) for s, t in all_trades if _in_window(t, TEST_START, TEST_END)])
        oos_port = _allocate_portfolio_slots([(s, t) for s, t in all_trades if _in_window(t, VAL_START, TEST_END)])

        m_train = _summarize_portfolio(train_port)
        m_val = _summarize_portfolio(val_port)
        m_test = _summarize_portfolio(test_port)
        m_oos = _summarize_portfolio(oos_port)

        # Cost sensitivity on OOS combined
        cost_sens = {}
        for mult in (0.5, 1.0, 1.5, 2.0):
            adj_oos: List[Tuple[str, SimulatedTrade]] = []
            for sym, tr in oos_port:
                new_cost = tr.execution_cost_inr * mult
                new_pnl = tr.gross_pnl - new_cost
                notional = max(tr.entry_price * tr.quantity, 1.0)
                adj_tr = SimulatedTrade(**{**tr.__dict__, "pnl": new_pnl, "execution_cost_inr": new_cost, "return_pct": (new_pnl / notional) * 100.0})
                adj_oos.append((sym, adj_tr))
            s_m = _summarize_portfolio(adj_oos)
            cost_sens[f"{mult}x"] = {"net_return_pct": s_m["net_return_pct"], "pf": s_m["profit_factor"], "expectancy_pct": s_m["expectancy_pct"]}

        # Phase 3B Acceptance Evaluation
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

        accepted = len(fail_reasons) == 0
        results.append(
            {
                "variant_id": spec.variant_id,
                "family": spec.family,
                "params": spec.params,
                "atr_stop_mult": spec.atr_stop_mult,
                "target_pct": spec.target_pct,
                "max_hold": spec.max_hold,
                "train": m_train,
                "validation": m_val,
                "test": m_test,
                "oos_combined": m_oos,
                "by_regime_oos": _group_breakdown(oos_port, lambda _, t: t.regime),
                "by_year_all": _group_breakdown(train_port + val_port + test_port, lambda _, t: t.entry_time[:4]),
                "top_instruments_oos": _group_breakdown(oos_port, lambda s, _: s)[:5],
                "cost_sensitivity_oos": cost_sens,
                "accepted": accepted,
                "fail_reasons": fail_reasons,
            }
        )

    payload = {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "universe_size": len(enriched_map),
        "splits": {
            "train": [TRAIN_START, TRAIN_END],
            "validation": [VAL_START, VAL_END],
            "test": [TEST_START, TEST_END],
        },
        "benchmark_nifty500": bench_splits,
        "variants": results,
    }
    OUT_LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise comparison report
    passed = [r for r in results if r["accepted"]]
    lines = [
        "# Phase 3 — Swing Strategy Validation Report (3 Strategies, 12 Variants)",
        "",
        f"- **Generated:** `{payload['generated_at']}`",
        f"- **Universe:** `{len(enriched_map)}` `PASS` Nifty 500 equities (`>= 1,150` bars; active-survivor universe, long-only NSE delivery)",
        f"- **Splits:** Train `{TRAIN_START} → {TRAIN_END}` | Validation `{VAL_START} → {VAL_END}` | Untouched Test `{TEST_START} → {TEST_END}`",
        f"- **Benchmark (`NIFTY500`):** Train `{bench_splits['train']['return_pct']:+.2f}%` (DD `{bench_splits['train']['max_drawdown_pct']:.2f}%`) | Validation `{bench_splits['validation']['return_pct']:+.2f}%` (DD `{bench_splits['validation']['max_drawdown_pct']:.2f}%`) | Test `{bench_splits['test']['return_pct']:+.2f}%` (DD `{bench_splits['test']['max_drawdown_pct']:.2f}%`) | OOS Combined `{bench_splits['oos_combined']['return_pct']:+.2f}%`",
        "",
        "## 1. All 12 Pre-Registered Variants (OOS Combined = Validation + Untouched Test)",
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

    lines.extend(["", "## 2. Phase 3B Acceptance Verdict", ""])
    if passed:
        lines.append(f"- **Candidates Eligible for Further Testing ({len(passed)}):** " + ", ".join(r["variant_id"] for r in passed))
    else:
        lines.append("- **No strategy variant passed all Phase 3B acceptance criteria.**")

    lines.extend(["", "## 3. Failure Reasons & Cost Sensitivity", ""])
    for r in results:
        cs = r["cost_sensitivity_oos"]
        cs_str = " | ".join(f"{k}: {v['expectancy_pct']:+.2f}% (PF {v['pf']:.2f})" for k, v in cs.items())
        lines.append(f"- **{r['variant_id']}** (`{'PASS' if r['accepted'] else 'FAIL'}`): {'; '.join(r['fail_reasons']) or 'All gates passed.'} — *Cost sensitivity:* {cs_str}")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_all()
    passed_ids = [v["variant_id"] for v in res["variants"] if v["accepted"]]
    print(f"Evaluated {len(res['variants'])} variants across {res['universe_size']} stocks. Passed: {passed_ids}")
