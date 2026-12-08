"""Phase 0 baseline harness for bitStockz.

Read-only measurement of the CURRENT production signal stack over a fixed
historical window.  It touches no production module: it only imports the
existing engines and simulates them, so the numbers recorded in
``docs/baseline_metrics.md`` are computed, reproducible and comparable against
every later phase.

What is measured (all on 1d bars, next-open execution, full Indian costs):
  * signals per trading day (strategy-level signal bars + symbol-days)
  * win rate, net expectancy %, profit factor, portfolio max drawdown
  * Brier score of the calibrated ML meta-model (pooled OOS folds)
  * contradiction count (same symbol+bar emitting both LONG and SHORT)

Usage:
    ./.venv/Scripts/python.exe scripts/baseline_metrics.py
    ./.venv/Scripts/python.exe scripts/baseline_metrics.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade  # noqa: E402
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine  # noqa: E402
from app.engines.ict.ict_strategy import ICTStrategyEngine  # noqa: E402
from app.engines.ml.features import FeatureEngineer  # noqa: E402
from app.engines.ml.models_tabular import TabularModelSuite  # noqa: E402
from app.engines.price_action.detector import PriceActionEngine  # noqa: E402
from app.engines.smc.smart_money import SmartMoneyConceptsEngine  # noqa: E402
from app.engines.strategies.base import StrategyContext  # noqa: E402
from app.engines.strategies.registry import StrategyRegistry  # noqa: E402
from app.engines.technical.indicators import TechnicalAnalysisEngine  # noqa: E402

# --- Fixed baseline definition (do not change between phases) -----------------
BASELINE_START = "2024-01-01"
BASELINE_END = "2026-06-30"
BASELINE_UNIVERSE: Tuple[str, ...] = (
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "LT",
    "ITC",
    "BHARTIARTL",
    "AXISBANK",
    "KOTAKBANK",
    "MARUTI",
)
BASELINE_HORIZONS = ("short_term", "general")  # daily-bar evaluable horizons
INITIAL_CAPITAL = 1_000_000.0
HOLD_BARS = {"short_term": 7, "general": 7, "swing": 20}
TARGET_PCT = {"short_term": 0.025, "general": 0.025, "swing": 0.06}
ATR_STOP_MULT = 1.8


def _fetch(symbols: Tuple[str, ...], start: str, end: str) -> Dict[str, pd.DataFrame]:
    engine = IndianStockDataEngine()
    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            rep = engine.fetch_ohlcv(
                sym,
                timeframe="1d",
                exchange="NSE",
                start_dt=datetime.fromisoformat(start),
                end_dt=datetime.fromisoformat(end),
                min_bars=120,
                enforce_freshness=False,
            )
        except Exception as exc:  # pragma: no cover - network/dependency guard
            print(f"  ! {sym}: fetch error {type(exc).__name__}: {exc}")
            continue
        if not rep.passed or rep.cleaned_df is None or rep.cleaned_df.empty:
            print(f"  ! {sym}: rejected by validator ({rep.stale_reason or rep.warnings[:2]})")
            continue
        df = rep.cleaned_df
        tz = getattr(df.index, "tz", None)
        lo = pd.Timestamp(start, tz=tz) if tz is not None else pd.Timestamp(start)
        hi = pd.Timestamp(end, tz=tz) + (pd.Timedelta(days=1) if tz is not None else pd.Timedelta(days=1))
        df = df[(df.index >= lo) & (df.index <= hi)]
        if len(df) < 150:
            print(f"  ! {sym}: only {len(df)} bars in window, skipped")
            continue
        out[sym] = df
        print(f"  + {sym}: {len(df)} bars  {df.index[0].date()} -> {df.index[-1].date()}")
    return out


def _context(symbol: str, enriched: pd.DataFrame, horizon: str) -> StrategyContext:
    return StrategyContext(
        symbol=symbol,
        timeframe="1d",
        enriched_df=enriched,
        technical=TechnicalAnalysisEngine().summarize(enriched),
        price_action=PriceActionEngine().analyze(enriched),
        smc=SmartMoneyConceptsEngine().analyze(enriched),
        ict=ICTStrategyEngine().analyze(enriched),
        horizon=horizon,
    )


def _run_symbol(
    symbol: str,
    df: pd.DataFrame,
    registry: StrategyRegistry,
    backtester: BacktestingEngine,
    horizon: str,
) -> Dict[str, Any]:
    enriched = TechnicalAnalysisEngine().compute_dataframe(df)
    ctx = _context(symbol, enriched, horizon)
    strategies = [s for s in registry.list_strategies(horizon=horizon)]
    result: Dict[str, Any] = {
        "symbol": symbol,
        "horizon": horizon,
        "bars": int(len(enriched)),
        "trades": [],
        "signal_bars": {},
        "signals": {},
        "sleeves": [],
    }

    for strat in strategies:
        try:
            sig = strat.signal_series(ctx)
        except Exception as exc:
            result["signals"][strat.strategy_name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        sig = pd.Series(sig, index=enriched.index).fillna(0).astype(int)
        sig.name = strat.strategy_name
        long_bars = int((sig > 0).sum())
        short_bars = int((sig < 0).sum())
        result["signal_bars"][strat.strategy_name] = long_bars + short_bars
        result["signals"][strat.strategy_name] = {"long_bars": long_bars, "short_bars": short_bars, "_series": sig}

        try:
            sim = backtester.run_signal_series_backtest(
                enriched=enriched,
                signals=sig,
                strategy_name=strat.strategy_name,
                initial_capital=INITIAL_CAPITAL,
                target_return_pct=TARGET_PCT[horizon],
                atr_stop_mult=ATR_STOP_MULT,
                max_holding_bars=HOLD_BARS[horizon],
                horizon=horizon,
            )
        except Exception as exc:
            result["signals"][strat.strategy_name]["error"] = f"backtest {type(exc).__name__}: {exc}"
            continue
        trades: List[SimulatedTrade] = sim["trades"]
        result["trades"].extend(trades)
        if trades:
            result["sleeves"].append(
                {
                    "symbol": symbol,
                    "strategy": strat.strategy_name,
                    "trades": len(trades),
                    "pnl": round(sum(t.pnl for t in trades), 2),
                    "max_dd_pct": float(sim["max_drawdown_pct"]),
                    "trades_list": trades,
                }
            )
    return result


def _contradictions(per_symbol: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Count symbol/bars where independent strategies emit LONG and SHORT simultaneously."""
    total_conflict_bars = 0
    symbols_with_conflict = 0
    examples: List[Dict[str, Any]] = []
    for res in per_symbol:
        series = [
            v["_series"]
            for v in res["signals"].values()
            if isinstance(v, dict) and "_series" in v
        ]
        if not series:
            continue
        matrix = pd.concat(series, axis=1)
        long_any = (matrix > 0).any(axis=1)
        short_any = (matrix < 0).any(axis=1)
        conflict = long_any & short_any
        n = int(conflict.sum())
        if n:
            symbols_with_conflict += 1
            total_conflict_bars += n
            for ts in conflict[conflict].index[:2]:
                longs = [c for c in matrix.columns if matrix.loc[ts, c] > 0]
                shorts = [c for c in matrix.columns if matrix.loc[ts, c] < 0]
                if len(examples) < 8:
                    examples.append(
                        {
                            "symbol": res["symbol"],
                            "date": str(pd.Timestamp(ts).date()),
                            "long_strategies": longs[:4],
                            "short_strategies": shorts[:4],
                        }
                    )
    return {
        "conflicting_symbol_bars": total_conflict_bars,
        "symbols_with_conflict": symbols_with_conflict,
        "examples": examples,
    }


def _trade_metrics(trades: List[SimulatedTrade]) -> Dict[str, Any]:
    if not trades:
        return {"trades": 0, "win_rate_pct": 0.0, "expectancy_pct": 0.0, "profit_factor": 0.0,
                "avg_win_pct": 0.0, "avg_loss_pct": 0.0, "net_return_pct": 0.0,
                "total_costs_inr": 0.0, "max_consec_losses": 0}
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl < 0]
    win_rets = [t.return_pct for t in wins]
    loss_rets = [abs(t.return_pct) for t in losses]
    p_win = len(wins) / len(trades)
    avg_w = float(np.mean(win_rets)) if win_rets else 0.0
    avg_l = float(np.mean(loss_rets)) if loss_rets else 0.0
    win_sum = sum(t.pnl for t in wins)
    loss_sum = sum(abs(t.pnl) for t in losses)

    streak = best = 0
    for t in sorted(trades, key=lambda x: x.exit_time):
        if t.pnl < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0

    return {
        "trades": len(trades),
        "win_rate_pct": round(p_win * 100.0, 2),
        "expectancy_pct": round(p_win * avg_w - (1.0 - p_win) * avg_l, 3),
        "profit_factor": round(win_sum / loss_sum, 2) if loss_sum > 0 else (99.99 if win_sum > 0 else 0.0),
        "avg_win_pct": round(avg_w, 2),
        "avg_loss_pct": round(avg_l, 2),
        "net_return_pct": round(sum(t.pnl for t in trades) / INITIAL_CAPITAL * 100.0, 2),
        "total_costs_inr": round(sum(t.execution_cost_inr for t in trades), 2),
        "max_consec_losses": best,
    }


def _portfolio_drawdown(sleeves: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Equal-capital sleeve book: monthly equity of every (symbol, strategy) run."""
    if not sleeves:
        return {"portfolio_max_dd_pct": 0.0, "sleeve_max_dd_pct": {"mean": 0.0, "worst": 0.0}}
    monthly: Dict[str, float] = defaultdict(float)
    for sl in sleeves:
        for t in sl["trades_list"]:
            monthly[str(t.exit_time)[:7]] += float(t.pnl)

    running = 0.0
    peak = 0.0
    max_dd = 0.0
    book = len(sleeves) * INITIAL_CAPITAL
    for month in sorted(monthly):
        running += monthly[month]
        equity = book + running
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak * 100.0)
    dds = [s["max_dd_pct"] for s in sleeves]
    return {
        "portfolio_max_dd_pct": round(max_dd, 2),
        "sleeve_max_dd_pct": {"mean": round(float(np.mean(dds)), 2), "worst": round(float(np.max(dds)), 2)},
        "sleeves": len(sleeves),
    }


def _ml_brier(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Pooled OOS Brier of the calibrated meta-model on the same window/universe."""
    fe = FeatureEngineer()
    suite = TabularModelSuite()
    pooled_p: List[np.ndarray] = []
    pooled_y: List[np.ndarray] = []
    per_model: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    per_symbol: Dict[str, Any] = {}
    n_features = 0

    for sym, df in datasets.items():
        enriched = TechnicalAnalysisEngine().compute_dataframe(df)
        try:
            X, y_dir, y_t1, _y_fwd, X_latest = fe.prepare_supervised_dataset(enriched, "short_term")
        except Exception as exc:
            per_symbol[sym] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        if len(X) < 120 or y_t1.nunique() < 2:
            per_symbol[sym] = {"skipped": f"n={len(X)} classes={int(y_t1.nunique())}"}
            continue
        n_features = len(X.columns)
        try:
            evals = suite.fit_and_evaluate(X, y_t1, X_latest, fast_mode=True)
        except Exception as exc:
            per_symbol[sym] = {"error": f"fit {type(exc).__name__}: {exc}"}
            continue
        sym_p, sym_y = [], []
        for name, ev in evals.items():
            mask = ev.oof_mask
            if mask.sum() < 20:
                continue
            p = np.clip(ev.oof_calibrated_probs[mask] if ev.oof_calibrated_probs.size else ev.oof_probs[mask], 0.01, 0.99)
            yv = y_t1.to_numpy(dtype=int)[mask]
            per_model[name].append((p, yv))
            sym_p.append(p)
            sym_y.append(yv)
        if sym_p:
            p_all = np.concatenate(sym_p)
            y_all = np.concatenate(sym_y)
            pooled_p.append(p_all)
            pooled_y.append(y_all)
            per_symbol[sym] = {
                "n_oos": int(len(y_all)),
                "brier": round(float(np.mean((p_all - y_all) ** 2)), 4),
                "base_rate": round(float(np.mean(y_all)), 4),
            }
        else:
            per_symbol[sym] = {"skipped": "no OOS folds"}

    out: Dict[str, Any] = {"per_symbol": per_symbol, "n_features": n_features}
    if pooled_p:
        p = np.concatenate(pooled_p)
        y = np.concatenate(pooled_y)
        out["pooled_brier"] = round(float(np.mean((p - y) ** 2)), 4)
        out["pooled_accuracy"] = round(float(np.mean((p >= 0.5).astype(int) == y)), 4)
        out["pooled_n_oos"] = int(len(y))
        out["pooled_base_rate"] = round(float(np.mean(y)), 4)
        out["brier_skill_vs_base_rate"] = round(
            1.0 - float(np.mean((p - y) ** 2)) / float(np.mean((np.mean(y) - y) ** 2)), 4
        )
        out["per_model_brier"] = {
            k: round(float(np.mean((np.concatenate([a for a, _ in v]) - np.concatenate([b for _, b in v])) ** 2)), 4)
            for k, v in per_model.items()
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0 baseline metrics")
    ap.add_argument("--start", default=BASELINE_START)
    ap.add_argument("--end", default=BASELINE_END)
    ap.add_argument("--json", default="docs/baseline_metrics.json")
    ap.add_argument("--no-ml", action="store_true", help="skip the ML Brier measurement")
    args = ap.parse_args()

    print(f"Phase 0 baseline | window {args.start} -> {args.end} | {len(BASELINE_UNIVERSE)} symbols")
    print("Fetching 1d bars ...")
    datasets = _fetch(BASELINE_UNIVERSE, args.start, args.end)
    if not datasets:
        print("FATAL: no usable data fetched; baseline cannot be computed.")
        return 2

    registry = StrategyRegistry()
    backtester = BacktestingEngine()
    per_symbol: List[Dict[str, Any]] = []
    all_trades: List[SimulatedTrade] = []
    sleeves: List[Dict[str, Any]] = []

    for horizon in BASELINE_HORIZONS:
        print(f"Running {len(registry.list_strategies(horizon=horizon))} '{horizon}' strategies ...")
        for sym, df in datasets.items():
            res = _run_symbol(sym, df, registry, backtester, horizon)
            per_symbol.append(res)
            all_trades.extend(res["trades"])
            sleeves.extend(res["sleeves"])
            print(
                f"  {sym:10s} {horizon:11s} bars={res['bars']:4d} "
                f"signal_bars={sum(res['signal_bars'].values()):5d} trades={len(res['trades']):4d}"
            )

    trading_days = int(np.mean([len(df) for df in datasets.values()]))
    total_signal_bars = sum(sum(r["signal_bars"].values()) for r in per_symbol)
    symbol_days = 0
    per_symbol_best: List[Dict[str, Any]] = []
    for r in per_symbol:
        series = [v["_series"] for v in r["signals"].values() if isinstance(v, dict) and "_series" in v]
        if not series:
            continue
        m = pd.concat(series, axis=1)
        symbol_days += int(((m != 0).any(axis=1)).sum())
    per_symbol_best = [
        {"symbol": s["symbol"], "sleeves": len(s["sleeves"]), "trades": len(s["trades"]),
         "pnl": round(sum(t.pnl for t in s["trades"]), 2)}
        for s in per_symbol
    ]

    result: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": {"start": args.start, "end": args.end, "trading_days_per_symbol": trading_days},
        "universe": list(datasets.keys()),
        "config": {
            "horizons": list(BASELINE_HORIZONS),
            "execution": "next bar open",
            "costs": "indian statutory + spread/slippage/impact (DELIVERY)",
            "atr_stop_mult": ATR_STOP_MULT,
            "hold_bars": HOLD_BARS,
            "target_pct": TARGET_PCT,
            "initial_capital_per_sleeve": INITIAL_CAPITAL,
        },
        "signal_frequency": {
            "strategy_signal_bars_total": total_signal_bars,
            "strategy_signal_bars_per_day": round(total_signal_bars / max(trading_days, 1), 2),
            "symbol_days_with_signal": symbol_days,
            "symbol_signals_per_day": round(symbol_days / max(trading_days, 1), 2),
            "per_symbol": {r["symbol"]: sum(r["signal_bars"].values()) for r in per_symbol},
        },
        "trade_metrics": _trade_metrics(all_trades),
        "drawdown": _portfolio_drawdown(sleeves),
        "contradictions": _contradictions(per_symbol),
        "per_symbol": per_symbol_best,
        "per_strategy": {},
    }

    by_strat: Dict[str, List[SimulatedTrade]] = defaultdict(list)
    for t in all_trades:
        by_strat[t.strategy_name].append(t)
    result["per_strategy"] = {k: _trade_metrics(v) for k, v in sorted(by_strat.items())}

    if not args.no_ml:
        print("Measuring calibrated ML Brier score (fast_mode tabular suite) ...")
        result["ml"] = _ml_brier(datasets)

    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_path}")
    print(json.dumps({k: result[k] for k in ("signal_frequency", "trade_metrics", "drawdown", "contradictions") if k in result}, indent=2, default=str)[:3000])
    if "ml" in result:
        print("ML:", json.dumps({k: v for k, v in result["ml"].items() if k != "per_symbol"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
