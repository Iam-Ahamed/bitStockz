"""Arbitration-aware re-baseline: expectancy of the signals that are actually delivered.

``baseline_metrics.py`` replays each strategy's raw signal series and never enters
``SignalService``, so it measures *candidate* signals, not the one adjudicated signal per
(symbol, horizon) that the platform delivers.  This harness closes that gap: every bar is
pushed through the real ``SignalArbiter`` (chain -> hysteresis -> lifecycle) with evidence
computed only from bars at or before that bar, and only the surviving directional signals
are backtested with the same engine, costs and next-open execution as the baseline.

What is measured:
  * stage funnel: how many candidates each chain stage blocked, and the final action mix
  * candidate vs arbitrated trade metrics (win rate, net expectancy, profit factor, DD)
  * per-symbol and per-horizon breakdown of the arbitrated result

Evidence sources (all causal, no future bars):
  * regime      - ``MarketIntelligenceEngine`` on a trailing benchmark window, refreshed
                  every ``REFRESH_BARS`` bars
  * htf_bias    - ``MultiTimeframeEngine`` weekly item bias (same rule as
                  ``build_analysis_snapshot``: ``mtf_items[-1]["bias"]``), refreshed
  * ml          - out-of-fold calibrated probabilities from the purged + embargoed
                  expanding-window CV in ``TabularModelSuite``
  * levels      - ``RiskManager.evaluate_risk_gate`` (real gate, real ATR, real costs)
  * trigger     - ``trigger_entry_type`` below, a causal mirror of the breakout/pullback
                  rule in ``EntryQualityEvaluator`` (documented approximation)

Known approximations, reported in the output under ``limitations``:
  * when several strategies fire on the same bar the first one in registry order is used,
    because per-bar ``selection_score`` is only computed inside ``SignalService``
  * the trigger gate is the documented causal rule above, not the full 6-gate evaluator
  * confidence is a constant, so hysteresis only ever sees the cooldown/min-hold clocks

Usage:
    ./.venv/Scripts/python.exe scripts/arbitration_metrics.py
    ./.venv/Scripts/python.exe scripts/arbitration_metrics.py --json ../docs/arbitration_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (BACKEND_ROOT, BACKEND_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.engines.arbitration.arbiter import SignalArbiter  # noqa: E402
from app.engines.backtesting.engine import BacktestingEngine, SimulatedTrade  # noqa: E402
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine  # noqa: E402
from app.engines.market_intelligence.intelligence import MarketIntelligenceEngine  # noqa: E402
from app.engines.ml.features import FeatureEngineer  # noqa: E402
from app.engines.ml.models_tabular import TabularModelSuite  # noqa: E402
from app.engines.mtf.analyzer import MultiTimeframeEngine  # noqa: E402
from app.engines.risk.manager import RiskManagementEngine  # noqa: E402
from app.engines.strategies.base import StrategyContext  # noqa: E402
from app.engines.strategies.registry import StrategyRegistry  # noqa: E402
from app.engines.technical.indicators import TechnicalAnalysisEngine  # noqa: E402
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut  # noqa: E402

from baseline_metrics import (  # noqa: E402
    ATR_STOP_MULT,
    BASELINE_END,
    BASELINE_HORIZONS,
    BASELINE_START,
    BASELINE_UNIVERSE,
    HOLD_BARS,
    INITIAL_CAPITAL,
    TARGET_PCT,
    _fetch,
    _trade_metrics,
)

WARMUP_BARS = 60
REFRESH_BARS = 20
REGIME_LOOKBACK_BARS = 250
MIN_REL_VOL_FOR_BREAKOUT = 1.2
PULLBACK_BAND = 0.008
HARNESS_CONFIDENCE = 70.0

# Registry horizon -> HorizonType used by the risk gate and the MTF weights table.
_HORIZON_TYPE = {"short_term": HorizonType.SHORT_TERM, "general": HorizonType.SWING}
_MTF_HORIZON = {"short_term": "short_term", "general": "swing"}


class _NullStore:
    """State store that never reads or writes: the harness must not touch live arbiter state."""

    def read(self) -> Dict[str, Any]:
        return {}

    def write(self, _payload: Dict[str, Any]) -> None:
        return None


def trigger_entry_type(
    *,
    direction: str,
    close: float,
    high: float,
    low: float,
    ema_20: float,
    prior_high_20: float,
    prior_low_20: float,
    rel_vol: float,
) -> str:
    """Causal mirror of the breakout/pullback trigger rule: BREAKOUT | PULLBACK | WATCH."""
    if direction == "BULLISH":
        if close > prior_high_20 and rel_vol >= MIN_REL_VOL_FOR_BREAKOUT:
            return "BREAKOUT"
        if low <= ema_20 * (1.0 + PULLBACK_BAND) and close > ema_20:
            return "PULLBACK"
        return "WATCH"
    if close < prior_low_20 and rel_vol >= MIN_REL_VOL_FOR_BREAKOUT:
        return "BREAKOUT"
    if high >= ema_20 * (1.0 - PULLBACK_BAND) and close < ema_20:
        return "PULLBACK"
    return "WATCH"


def summarize_funnel(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-bar arbiter outcomes into a stage funnel and an action mix."""
    actions: Counter[str] = Counter()
    blocked: Counter[str] = Counter()
    lifecycle: Counter[str] = Counter()
    hysteresis: Counter[str] = Counter()
    for rec in records:
        actions[str(rec.get("action"))] += 1
        stage = rec.get("blocked_stage")
        if stage:
            blocked[str(stage)] += 1
        if rec.get("lifecycle_state"):
            lifecycle[str(rec["lifecycle_state"])] += 1
        if rec.get("hysteresis_rule"):
            hysteresis[str(rec["hysteresis_rule"])] += 1
    candidates = len(records)
    delivered = actions.get("BUY", 0) + actions.get("SELL", 0)
    return {
        "candidates": candidates,
        "delivered": delivered,
        "delivery_rate_pct": round(delivered / candidates * 100.0, 2) if candidates else 0.0,
        "actions": dict(actions),
        "blocked_by_stage": dict(blocked.most_common()),
        "lifecycle_states": dict(lifecycle),
        "hysteresis_rules": dict(hysteresis),
    }


def _weekly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna()


def _ml_probabilities(
    enriched: pd.DataFrame,
) -> Tuple[Dict[pd.Timestamp, float], Dict[pd.Timestamp, float], Dict[str, Any]]:
    """Out-of-fold calibrated bullish probabilities and the causal base rate per bar."""
    fe = FeatureEngineer()
    suite = TabularModelSuite()
    try:
        X, _y_dir, y_t1, _y_fwd, _X_latest = fe.prepare_supervised_dataset(enriched, "short_term")
    except Exception as exc:
        return {}, {}, {"error": f"{type(exc).__name__}: {exc}"}
    if len(X) < 120 or y_t1.nunique() < 2:
        return {}, {}, {"skipped": f"n={len(X)} classes={int(y_t1.nunique())}"}
    try:
        evals = suite.fit_and_evaluate(X, y_t1, X.iloc[[-1]], fast_mode=True)
    except Exception as exc:
        return {}, {}, {"error": f"fit {type(exc).__name__}: {exc}"}

    probs: List[np.ndarray] = []
    mask = np.zeros(len(X), dtype=bool)
    per_model: Dict[str, Any] = {}
    for name, ev in evals.items():
        m = np.asarray(ev.oof_mask, dtype=bool)
        if m.sum() < 20:
            continue
        raw = getattr(ev, "oof_calibrated_probs", None)
        p = np.asarray(raw if raw is not None and np.size(raw) else ev.oof_probs, dtype=float)
        probs.append(np.clip(p, 0.01, 0.99))
        mask |= m
        per_model[name] = {"is_calibrated": bool(getattr(ev, "is_calibrated", False))}
    if not probs:
        return {}, {}, {"skipped": "no OOS folds"}

    ensemble = np.mean(np.vstack(probs), axis=0)
    idx = X.index
    y_arr = y_t1.to_numpy(dtype=int)
    out = {idx[i]: float(ensemble[i]) for i in range(len(idx)) if mask[i]}

    # Causal base rate: strictly prior OOF labels (up to bar i-1) so bar i's label never leaks.
    masked = [i for i in range(len(idx)) if mask[i]]
    y_masked = y_arr[mask]
    n_masked = len(y_masked)
    if n_masked > 0:
        cum = np.cumsum(y_masked, dtype=float)
        prior_sum = np.concatenate(([0.0], cum[:-1]))
        counts = np.arange(n_masked, dtype=float)
        running = np.where(counts > 0, prior_sum / np.maximum(counts, 1.0), 0.5)
    else:
        running = np.array([], dtype=float)
    base_by_ts = {idx[i]: float(r) for i, r in zip(masked, running)}

    return out, base_by_ts, {
        "n_oos": int(mask.sum()),
        "base_rate": round(float(np.mean(y_masked)), 4) if len(y_masked) else None,
        "mean_probability": round(float(np.mean(ensemble[mask])), 4) if mask.any() else None,
        "per_model_metrics": per_model,
    }


def _benchmark(datasets: Dict[str, pd.DataFrame], start: str, end: str) -> Tuple[pd.DataFrame, str]:
    """NIFTY 50 daily bars, or an equal-weight synthetic index if the fetch fails."""
    try:
        rep = IndianStockDataEngine().fetch_ohlcv(
            "^NSEI",
            timeframe="1d",
            exchange="NSE",
            start_dt=datetime.fromisoformat(start),
            end_dt=datetime.fromisoformat(end),
            min_bars=120,
            enforce_freshness=False,
        )
        if rep.passed and rep.cleaned_df is not None and len(rep.cleaned_df) > 120:
            return rep.cleaned_df, "NIFTY_50"
    except Exception:
        pass
    closes = pd.concat({s: d["close"] for s, d in datasets.items()}, axis=1).dropna(how="all")
    synth = closes.pct_change().mean(axis=1).fillna(0.0).add(1.0).cumprod() * 100.0
    frame = pd.DataFrame(
        {
            "open": synth,
            "high": synth,
            "low": synth,
            "close": synth,
            "volume": 1_000_000.0,
        },
        index=closes.index,
    )
    return frame, "EQUAL_WEIGHT_SYNTHETIC"


def _regime_series(bench_enriched: pd.DataFrame, index: pd.DatetimeIndex) -> Dict[pd.Timestamp, str]:
    """Regime per refresh block, classified on a trailing window only."""
    engine = MarketIntelligenceEngine()
    out: Dict[pd.Timestamp, str] = {}
    current = "UNKNOWN"
    for i, ts in enumerate(index):
        if i % REFRESH_BARS == 0:
            hist = bench_enriched[bench_enriched.index <= ts].tail(REGIME_LOOKBACK_BARS)
            if len(hist) >= 60:
                try:
                    current = str(engine.classify_regime(hist).get("regime") or "UNKNOWN")
                except Exception:
                    current = "UNKNOWN"
        out[ts] = current
    return out


def _htf_bias_series(
    df: pd.DataFrame, weekly: pd.DataFrame, index: pd.DatetimeIndex, horizon: str
) -> Dict[pd.Timestamp, str]:
    """Weekly bias per refresh block from the real MTF engine (production rule: last item)."""
    engine = MultiTimeframeEngine()
    out: Dict[pd.Timestamp, str] = {}
    current = "NEUTRAL"
    mtf_horizon = _MTF_HORIZON.get(horizon, "short_term")
    for i, ts in enumerate(index):
        if i % REFRESH_BARS == 0:
            daily_slice = df[df.index <= ts].tail(REGIME_LOOKBACK_BARS)
            w_pos = int(weekly.index.searchsorted(ts, side="right"))
            weekly_slice = weekly.iloc[max(0, w_pos - 60) : w_pos]
            if len(daily_slice) >= 60 and len(weekly_slice) >= 20:
                try:
                    res = engine.evaluate(
                        {"1d": daily_slice, "1wk": weekly_slice}, horizon=mtf_horizon
                    )
                    items = list(res.get("items") or [])
                    current = str(items[-1]["bias"]) if items else "NEUTRAL"
                except Exception:
                    current = "NEUTRAL"
        out[ts] = current
    return out


def _signal(
    *,
    symbol: str,
    horizon: str,
    action: SignalAction,
    strategy_name: str,
    entry_type: str,
    plan: RiskPlanOut,
    regime: str,
    ts: pd.Timestamp,
) -> SignalOut:
    return SignalOut(
        symbol=symbol,
        exchange="NSE",
        horizon=_HORIZON_TYPE.get(horizon, HorizonType.SHORT_TERM),
        timeframe="1d",
        action=action,
        strategy_id=strategy_name,
        strategy_name=strategy_name,
        entry_type=entry_type,
        confidence_score=HARNESS_CONFIDENCE,
        composite_score=0.0,
        regime=regime,
        risk_plan=plan,
        rationale=[f"Harness candidate from {strategy_name}."],
        component_scores={},
        shap_drivers={},
        generated_at=ts.to_pydatetime(),
    )


def _run_symbol(
    symbol: str,
    df: pd.DataFrame,
    registry: StrategyRegistry,
    backtester: BacktestingEngine,
    horizon: str,
    bench_enriched: pd.DataFrame,
) -> Dict[str, Any]:
    tech_engine = TechnicalAnalysisEngine()
    risk_engine = RiskManagementEngine()
    enriched = tech_engine.compute_dataframe(df)
    weekly = _weekly(df)
    index = enriched.index

    ctx = StrategyContext(
        symbol=symbol,
        timeframe="1d",
        enriched_df=enriched,
        technical=tech_engine.summarize(enriched),
        price_action={},
        smc={},
        ict={},
        horizon=horizon,
    )

    series: Dict[str, pd.Series] = {}
    for strat in registry.list_strategies(horizon=horizon):
        try:
            sig = strat.signal_series(ctx)
        except Exception:
            continue
        series[strat.strategy_name] = pd.Series(sig, index=index).fillna(0).astype(int)
    if not series:
        return {"symbol": symbol, "horizon": horizon, "skipped": "no strategy series"}

    ml_probs, ml_base, ml_meta = _ml_probabilities(enriched)
    regimes = _regime_series(bench_enriched, index)
    htf = _htf_bias_series(df, weekly, index, horizon)

    arbiter = SignalArbiter(state_store=_NullStore())
    arbiter.reset()

    prior_high_20 = enriched["high"].shift(1).rolling(20, min_periods=5).max()
    prior_low_20 = enriched["low"].shift(1).rolling(20, min_periods=5).min()
    turnover = (enriched["close"] * enriched["volume"]).rolling(20, min_periods=5).mean()

    names = list(series)
    candidate = pd.Series(0, index=index, dtype=int)
    approved = pd.Series(0, index=index, dtype=int)
    # Exit level named by the production risk plan for each signal bar. The platform exits at
    # ``target_1``, so the backtest must use the same level instead of a fixed percentage.
    plan_targets = pd.Series(np.nan, index=index, dtype=float)
    records: List[Dict[str, Any]] = []
    multi_candidate_bars = 0

    for i in range(WARMUP_BARS, len(index) - 1):
        ts = index[i]
        fired = [n for n in names if int(series[n].iloc[i]) != 0]
        if not fired:
            continue
        if len(fired) > 1:
            multi_candidate_bars += 1
        name = fired[0]
        raw = int(series[name].iloc[i])
        direction = "BULLISH" if raw > 0 else "BEARISH"
        action = SignalAction.BUY if raw > 0 else SignalAction.SELL
        candidate.iloc[i] = raw

        close = float(enriched["close"].iloc[i])
        atr = float(enriched["atr_14"].iloc[i] or 0.0)
        ema_20 = float(enriched["ema_20"].iloc[i] or close)
        rel_vol = float(enriched["relative_volume"].iloc[i] or 1.0)
        entry_type = trigger_entry_type(
            direction=direction,
            close=close,
            high=float(enriched["high"].iloc[i]),
            low=float(enriched["low"].iloc[i]),
            ema_20=ema_20,
            prior_high_20=float(prior_high_20.iloc[i] or close),
            prior_low_20=float(prior_low_20.iloc[i] or close),
            rel_vol=rel_vol,
        )

        setup = {
            "strategy_name": name,
            "direction": direction,
            "confirmed": True,
            "selection_score": 0.0,
        }
        gate = risk_engine.evaluate_risk_gate(
            action=action,
            entry_price=close,
            atr_14=max(atr, close * 0.004),
            horizon=_HORIZON_TYPE.get(horizon, HorizonType.SHORT_TERM),
            avg_daily_turnover_inr=float(turnover.iloc[i] or 50_000_000.0),
            regime=regimes.get(ts, "UNKNOWN"),
            strategy_setup=setup,
        )
        plan: RiskPlanOut = gate["plan"]
        plan.entry_type = entry_type
        plan_targets.iloc[i] = float(plan.target_1) if plan.target_1 else np.nan

        sig = _signal(
            symbol=symbol,
            horizon=horizon,
            action=action,
            strategy_name=name,
            entry_type=entry_type,
            plan=plan,
            regime=regimes.get(ts, "UNKNOWN"),
            ts=ts,
        )
        prob = ml_probs.get(ts)
        ml_evidence: Dict[str, Any] = {}
        if prob is not None:
            ml_evidence["bullish_probability"] = prob
            if ts in ml_base:
                ml_evidence["positive_rate"] = ml_base[ts]
        res = arbiter.arbitrate(
            symbol=symbol,
            exchange="NSE",
            horizon=horizon,
            candidate_action=action,
            confidence=HARNESS_CONFIDENCE,
            regime=regimes.get(ts, "UNKNOWN"),
            htf_bias=htf.get(ts, "NEUTRAL"),
            signal=sig,
            setup=setup,
            technical={"close": close},
            ml=ml_evidence,
            is_stale=False,
            price=close,
            now=ts.to_pydatetime(),
        )
        records.append(
            {
                "date": str(ts.date()),
                "strategy": name,
                "candidate": action.value,
                "action": res.action.value,
                "blocked_stage": res.blocked_stage,
                "lifecycle_state": res.lifecycle_state,
                "hysteresis_rule": res.hysteresis_rule,
            }
        )
        if res.action in (SignalAction.BUY, SignalAction.SELL):
            approved.iloc[i] = 1 if res.action == SignalAction.BUY else -1

    def _backtest(sig_series: pd.Series, label: str) -> Dict[str, Any]:
        if int((sig_series != 0).sum()) == 0:
            return {"trades": 0, "metrics": _trade_metrics([])}
        sim = backtester.run_signal_series_backtest(
            enriched=enriched,
            signals=sig_series,
            strategy_name=label,
            initial_capital=INITIAL_CAPITAL,
            target_return_pct=TARGET_PCT[horizon],
            atr_stop_mult=ATR_STOP_MULT,
            max_holding_bars=HOLD_BARS[horizon],
            horizon=horizon,
            target_prices=plan_targets,
        )
        trades: List[SimulatedTrade] = sim["trades"]
        return {
            "trades": len(trades),
            "metrics": _trade_metrics(trades),
            "max_drawdown_pct": float(sim["max_drawdown_pct"]),
            "trades_list": trades,
        }

    cand_bt = _backtest(candidate, f"{symbol}_{horizon}_candidate")
    appr_bt = _backtest(approved, f"{symbol}_{horizon}_arbitrated")

    return {
        "symbol": symbol,
        "horizon": horizon,
        "bars": int(len(enriched)),
        "candidate_bars": int((candidate != 0).sum()),
        "approved_bars": int((approved != 0).sum()),
        "multi_candidate_bars": multi_candidate_bars,
        "funnel": summarize_funnel(records),
        "ml": ml_meta,
        "candidate": {k: v for k, v in cand_bt.items() if k != "trades_list"},
        "arbitrated": {k: v for k, v in appr_bt.items() if k != "trades_list"},
        "_candidate_trades": cand_bt.get("trades_list", []),
        "_arbitrated_trades": appr_bt.get("trades_list", []),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Arbitration-aware re-baseline")
    ap.add_argument("--start", default=BASELINE_START)
    ap.add_argument("--end", default=BASELINE_END)
    ap.add_argument("--json", default="docs/arbitration_metrics.json")
    ap.add_argument("--symbols", default="", help="comma separated subset (default: baseline universe)")
    args = ap.parse_args()

    universe = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip()) or BASELINE_UNIVERSE
    print(f"Arbitration re-baseline | {args.start} -> {args.end} | {len(universe)} symbols")
    datasets = _fetch(universe, args.start, args.end)
    if not datasets:
        print("FATAL: no usable data fetched.")
        return 2

    bench_df, bench_source = _benchmark(datasets, args.start, args.end)
    bench_enriched = TechnicalAnalysisEngine().compute_dataframe(bench_df)
    print(f"Benchmark: {bench_source} ({len(bench_df)} bars)")

    registry = StrategyRegistry()
    backtester = BacktestingEngine()
    per_run: List[Dict[str, Any]] = []
    cand_trades: List[SimulatedTrade] = []
    appr_trades: List[SimulatedTrade] = []
    funnel_records: List[Dict[str, Any]] = []

    for horizon in BASELINE_HORIZONS:
        for sym, df in datasets.items():
            res = _run_symbol(sym, df, registry, backtester, horizon, bench_enriched)
            if "skipped" in res:
                print(f"  ! {sym} {horizon}: {res['skipped']}")
                continue
            cand_trades.extend(res.pop("_candidate_trades"))
            appr_trades.extend(res.pop("_arbitrated_trades"))
            per_run.append(res)
            f = res["funnel"]
            print(
                f"  {sym:10s} {horizon:11s} candidates={f['candidates']:5d} "
                f"delivered={f['delivered']:5d} ({f['delivery_rate_pct']:5.1f}%) "
                f"trades={res['arbitrated']['trades']:4d}"
            )

    if not per_run:
        print("FATAL: no symbol produced a candidate.")
        return 2

    trading_days = int(np.mean([len(df) for df in datasets.values()]))
    total_candidates = sum(r["funnel"]["candidates"] for r in per_run)
    total_delivered = sum(r["funnel"]["delivered"] for r in per_run)
    stage_totals: Counter[str] = Counter()
    action_totals: Counter[str] = Counter()
    for r in per_run:
        stage_totals.update(r["funnel"]["blocked_by_stage"])
        action_totals.update(r["funnel"]["actions"])

    result: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": {"start": args.start, "end": args.end, "trading_days_per_symbol": trading_days},
        "universe": list(datasets.keys()),
        "benchmark": bench_source,
        "config": {
            "horizons": list(BASELINE_HORIZONS),
            "execution": "next bar open",
            "costs": "indian statutory + spread/slippage/impact (DELIVERY)",
            "target": "risk plan target_1 per bar (fixed target_pct only as fallback)",
            "atr_stop_mult": ATR_STOP_MULT,
            "hold_bars": HOLD_BARS,
            "target_pct": TARGET_PCT,
            "warmup_bars": WARMUP_BARS,
            "refresh_bars": REFRESH_BARS,
            "regime_lookback_bars": REGIME_LOOKBACK_BARS,
            "harness_confidence": HARNESS_CONFIDENCE,
        },
        "signal_frequency": {
            "candidates": total_candidates,
            "delivered": total_delivered,
            "delivery_rate_pct": round(total_delivered / total_candidates * 100.0, 2) if total_candidates else 0.0,
            "candidates_per_day": round(total_candidates / max(trading_days, 1), 2),
            "delivered_per_day": round(total_delivered / max(trading_days, 1), 2),
        },
        "funnel": {
            "actions": dict(action_totals),
            "blocked_by_stage": dict(stage_totals.most_common()),
        },
        "candidate_trade_metrics": _trade_metrics(cand_trades),
        "arbitrated_trade_metrics": _trade_metrics(appr_trades),
        "per_horizon": {},
        "per_symbol": {},
        "runs": per_run,
        "limitations": [
            "One candidate per bar: when several strategies fire, the first in registry order is used "
            "because per-bar selection_score is only computed inside SignalService.",
            "The TRIGGER stage uses trigger_entry_type (causal breakout/pullback mirror), not the full "
            "six-gate EntryQualityEvaluator.",
            "Confidence is a constant, so hysteresis only exercises its cooldown/min-hold clocks.",
            "ML probabilities are out-of-fold from a purged + embargoed expanding-window CV; bars with "
            "no OOF fold have no probability and the ML veto blocks them, which silently removes the "
            "first part of the window from the delivered set.",
            "Exits use the risk plan target_1 of each signal; the plan stop equals the 1.8xATR stop "
            "used here because the harness setup carries no structural stop.",
            "Regime and HTF bias are refreshed every REFRESH_BARS bars, not every bar.",
        ],
    }

    for horizon in BASELINE_HORIZONS:
        runs = [r for r in per_run if r["horizon"] == horizon]
        if not runs:
            continue
        result["per_horizon"][horizon] = {
            "candidates": sum(r["funnel"]["candidates"] for r in runs),
            "delivered": sum(r["funnel"]["delivered"] for r in runs),
            "candidate_trades": sum(r["candidate"]["trades"] for r in runs),
            "arbitrated_trades": sum(r["arbitrated"]["trades"] for r in runs),
        }
    for sym in datasets:
        runs = [r for r in per_run if r["symbol"] == sym]
        if not runs:
            continue
        result["per_symbol"][sym] = {
            "candidates": sum(r["funnel"]["candidates"] for r in runs),
            "delivered": sum(r["funnel"]["delivered"] for r in runs),
            "arbitrated_trades": sum(r["arbitrated"]["trades"] for r in runs),
        }

    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out_path}")
    print(
        json.dumps(
            {
                "signal_frequency": result["signal_frequency"],
                "funnel": result["funnel"],
                "candidate_trade_metrics": result["candidate_trade_metrics"],
                "arbitrated_trade_metrics": result["arbitrated_trade_metrics"],
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
