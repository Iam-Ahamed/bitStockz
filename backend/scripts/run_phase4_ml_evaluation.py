"""Phase 4 — ML Integration Evaluation on Validated Deterministic Baseline (R_XSEC_RS_MONTHLY_V3).

Evaluates strictly chronological out-of-sample ML meta-labeling & calibrated probability
estimation on top of ``R_XSEC_RS_MONTHLY_V3``:
  1. Deterministic Baseline (R_XSEC_RS_MONTHLY_V3)
  2. Basic Rule-Based Filter (atr_pct <= 4.0 & rsi_14 <= 75.0)
  3. ML Filtering (LogisticRegression + HistGradientBoosting ensemble, Platt-calibrated)
  4. Calibrated Probability Ranking

Zero future leakage: trained on Train (2021-12-17..2024-12-20), calibrated on Validation
(2025-01-20..2025-12-24), and evaluated on Untouched Test (2026-01-26..2026-12-24).
"""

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
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.backtesting.engine import SimulatedTrade
from scripts.run_phase3_swing_validation import (
    DB_PATH,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
    _load_universe_data,
    _summarize_portfolio,
)
from scripts.run_phase3r_validation import _bench_regime_series

IST = ZoneInfo("Asia/Kolkata")
OUT_MD = ROOT_DIR / "docs" / "phase4_ml_evaluation_report.md"
OUT_JSON = ROOT_DIR / "docs" / "phase4_ml_evaluation_results.json"

FEATURE_COLS = [
    "roc_21",
    "roc_63",
    "roc_126",
    "rs_rank_pct",
    "rs_vs_bench_21",
    "rs_vs_bench_63",
    "dist_sma50_pct",
    "dist_sma200_pct",
    "sma50_slope_pct",
    "atr_pct",
    "realized_vol_20",
    "rsi_14",
    "adx_14",
    "rel_vol_20",
    "log_turnover_20",
    "bench_dist_sma200_pct",
    "bench_roc_21",
    "vix_close",
    "vix_roc_10",
]


def _load_vix(db_path: Path = DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT trade_date, close FROM daily_ohlcv_5y WHERE symbol='INDIAVIX' ORDER BY trade_date"
        ).fetchall()
    df = pd.DataFrame(rows, columns=["trade_date", "vix_close"])
    df.index = pd.to_datetime(df["trade_date"]).dt.tz_localize(IST)
    df = df.drop(columns=["trade_date"])
    df["vix_roc_10"] = (df["vix_close"].pct_change(10) * 100.0).fillna(0.0)
    return df


def _collect_xsec_candidates_and_outcomes(
    bench_reg: pd.DataFrame,
    vix_df: pd.DataFrame,
    enriched_map: Dict[str, pd.DataFrame],
    rebalance_days: int = 21,
    lookback: int = 126,
    top_n: int = 10,
    exit_rank: int = 15,
    start_date: str = TRAIN_START,
    end_date: str = TEST_END,
) -> pd.DataFrame:
    """Build causal trade-level dataset for all R_XSEC_RS_MONTHLY_V3 candidate entries."""
    dates = bench_reg.index
    date_strs = dates.strftime("%Y-%m-%d")
    mask = (date_strs >= start_date) & (date_strs <= end_date)
    win_indices = np.flatnonzero(mask)

    bench_dist_200 = ((bench_reg["close"] / bench_reg["sma_200"]) - 1.0) * 100.0
    bench_roc_21 = bench_reg["close"].pct_change(21) * 100.0
    vix_aligned = vix_df.reindex(dates, method="ffill").fillna({"vix_close": 15.0, "vix_roc_10": 0.0})

    syms = sorted(enriched_map.keys())
    feat_frames: Dict[str, pd.DataFrame] = {}
    closes: Dict[str, pd.Series] = {}
    eopens: Dict[str, pd.Series] = {}
    ecloses: Dict[str, pd.Series] = {}
    s50s: Dict[str, pd.Series] = {}
    s200s: Dict[str, pd.Series] = {}
    vols: Dict[str, pd.Series] = {}
    scores: Dict[str, pd.Series] = {}

    for sym in syms:
        enr = enriched_map[sym].reindex(dates)
        c = enr["close"]
        ret_lb = c.pct_change(lookback)
        vol20 = c.pct_change().rolling(20, min_periods=10).std().replace(0.0, np.nan)
        sc = ret_lb / vol20
        scores[sym] = sc
        closes[sym] = c
        eopens[sym] = enr["exec_open"]
        ecloses[sym] = enr["exec_close"]
        s50s[sym] = enr["sma_50"]
        s200s[sym] = enr["sma_200"]
        vols[sym] = enr["volume"].fillna(0.0)

        f = pd.DataFrame(index=dates)
        f["roc_21"] = c.pct_change(21) * 100.0
        f["roc_63"] = c.pct_change(63) * 100.0
        f["roc_126"] = ret_lb * 100.0
        f["rs_vs_bench_21"] = f["roc_21"] - bench_roc_21
        f["rs_vs_bench_63"] = f["roc_63"] - (bench_reg["close"].pct_change(63) * 100.0)
        f["dist_sma50_pct"] = ((c / enr["sma_50"]) - 1.0) * 100.0
        f["dist_sma200_pct"] = ((c / enr["sma_200"]) - 1.0) * 100.0
        f["sma50_slope_pct"] = enr["sma_50_slope_pct"]
        f["atr_pct"] = (enr["atr_14"] / c.replace(0.0, np.nan)) * 100.0
        f["realized_vol_20"] = vol20 * np.sqrt(252.0) * 100.0
        f["rsi_14"] = enr["rsi_14"]
        f["adx_14"] = enr["adx_14"]
        f["rel_vol_20"] = enr["relative_volume"]
        f["log_turnover_20"] = np.log1p((enr["exec_close"] * enr["volume"]).rolling(20, min_periods=5).mean().clip(lower=0.0))
        f["bench_dist_sma200_pct"] = bench_dist_200
        f["bench_roc_21"] = bench_roc_21
        f["vix_close"] = vix_aligned["vix_close"]
        f["vix_roc_10"] = vix_aligned["vix_roc_10"]
        feat_frames[sym] = f

    score_mat = pd.DataFrame(scores, index=dates)
    close_mat = pd.DataFrame(closes, index=dates)
    eopen_mat = pd.DataFrame(eopens, index=dates)
    eclose_mat = pd.DataFrame(ecloses, index=dates)
    sma50_mat = pd.DataFrame(s50s, index=dates)
    sma200_mat = pd.DataFrame(s200s, index=dates)
    vol_mat = pd.DataFrame(vols, index=dates)

    cost_calc = ExecutionCostCalculator(ExecutionCostConfig(mode="DELIVERY"))
    rebal_steps = [int(win_indices[s]) for s in range(0, len(win_indices) - 1, rebalance_days)]
    if int(win_indices[-2]) not in rebal_steps:
        rebal_steps.append(int(win_indices[-2]))

    records: List[Dict[str, Any]] = []
    # For every rebalance date sig_i, evaluate top-30 eligible candidates so ML has enough
    # observations to learn which leaders continue vs mean-revert, while tracking exact exit outcome
    for idx_pos, sig_i in enumerate(rebal_steps[:-1]):
        bull_mkt = bool(bench_reg["bull_200"].iloc[sig_i])
        if not bull_mkt:
            continue
        fill_i = sig_i + 1
        sc_row = score_mat.iloc[sig_i]
        c_row = close_mat.iloc[sig_i]
        eligible = (c_row > sma200_mat.iloc[sig_i]) & (c_row > sma50_mat.iloc[sig_i]) & sc_row.notna()
        ranked_syms = list(sc_row[eligible].sort_values(ascending=False).index)
        if not ranked_syms:
            continue

        n_elig = len(ranked_syms)
        sig_date_str = dates[sig_i].strftime("%Y-%m-%d")
        fill_date_str = str(dates[fill_i])

        for rank_idx, sym in enumerate(ranked_syms[:25]):
            px_in = float(eopen_mat.iloc[fill_i][sym])
            v_in = float(vol_mat.iloc[fill_i][sym])
            if not np.isfinite(px_in) or px_in <= 0 or v_in <= 0:
                continue
            qty = min(int(100_000.0 // px_in), max(1, int(float(vol_mat.iloc[sig_i][sym]) * 0.05)))
            if qty <= 0:
                continue
            turn_in = max(float(eclose_mat.iloc[sig_i][sym] * vol_mat.iloc[sig_i][sym]), 100_000.0)
            leg_in = cost_calc.calculate_leg("BUY", px_in, qty, avg_bar_turnover_inr=turn_in, is_opening=True, mode="DELIVERY")

            # Simulate exact strategy exit rule forward across subsequent rebalance steps
            exit_fill_i = rebal_steps[-1] + 1
            for next_sig_i in rebal_steps[idx_pos + 1 :]:
                next_bull = bool(bench_reg["bull_200"].iloc[next_sig_i])
                if not next_bull or next_sig_i == rebal_steps[-1]:
                    exit_fill_i = min(len(dates) - 1, next_sig_i + 1)
                    break
                n_sc = score_mat.iloc[next_sig_i]
                n_el = (close_mat.iloc[next_sig_i] > sma200_mat.iloc[next_sig_i]) & (close_mat.iloc[next_sig_i] > sma50_mat.iloc[next_sig_i]) & n_sc.notna()
                n_ranked = list(n_sc[n_el].sort_values(ascending=False).index)
                if sym not in n_ranked or (n_ranked.index(sym) + 1) > exit_rank:
                    exit_fill_i = min(len(dates) - 1, next_sig_i + 1)
                    break

            px_out = float(eopen_mat.iloc[exit_fill_i][sym])
            if not np.isfinite(px_out) or px_out <= 0:
                px_out = float(eclose_mat.iloc[max(0, exit_fill_i - 1)][sym])
            turn_out = max(float(eclose_mat.iloc[max(0, exit_fill_i - 1)][sym] * vol_mat.iloc[max(0, exit_fill_i - 1)][sym]), 100_000.0)
            leg_out = cost_calc.calculate_leg("SELL", px_out, qty, avg_bar_turnover_inr=turn_out, is_opening=False, mode="DELIVERY")

            gross = (px_out - px_in) * qty
            tot_cost = leg_in.total_cost_inr + leg_out.total_cost_inr
            net = gross - tot_cost
            ret_pct = (net / max(px_in * qty, 1.0)) * 100.0

            f_row = feat_frames[sym].iloc[sig_i].to_dict()
            f_row["rs_rank_pct"] = round(1.0 - (rank_idx / max(n_elig, 1)), 4)
            f_row.update(
                {
                    "symbol": sym,
                    "sig_date": sig_date_str,
                    "fill_date": fill_date_str,
                    "exit_date": str(dates[exit_fill_i]),
                    "exit_date_short": dates[exit_fill_i].strftime("%Y-%m-%d"),
                    "rank": rank_idx + 1,
                    "entry_price": round(px_in, 2),
                    "exit_price": round(px_out, 2),
                    "quantity": qty,
                    "gross_pnl": round(gross, 2),
                    "cost_inr": round(tot_cost, 2),
                    "net_pnl": round(net, 2),
                    "return_pct": round(ret_pct, 3),
                    "y_win": 1 if ret_pct > 0.0 else 0,
                }
            )
            records.append(f_row)

    df = pd.DataFrame(records)
    return df


def _simulate_selected(df_sub: pd.DataFrame, max_slots: int = 10, rank_col: str = "rank", ascending: bool = True) -> Dict[str, Any]:
    """Simulate 10-slot portfolio over non-overlapping rebalance entries from candidate subset."""
    if df_sub.empty:
        return _summarize_portfolio([])
    active: List[Tuple[str, str]] = []  # (sym, exit_date_short)
    trades: List[Tuple[str, SimulatedTrade]] = []
    for sig_d, grp in df_sub.groupby("sig_date", sort=True):
        active = [(s, xd) for s, xd in active if xd > sig_d]
        held_syms = {s for s, _ in active}
        open_slots = max_slots - len(active)
        if open_slots <= 0:
            continue
        cands = grp[~grp["symbol"].isin(held_syms)].sort_values(rank_col, ascending=ascending)
        for _, r in cands.head(open_slots).iterrows():
            active.append((str(r["symbol"]), str(r["exit_date_short"])))
            trades.append(
                (
                    str(r["symbol"]),
                    SimulatedTrade(
                        side="BUY",
                        entry_time=str(r["fill_date"]),
                        exit_time=str(r["exit_date"]),
                        entry_price=float(r["entry_price"]),
                        exit_price=float(r["exit_price"]),
                        quantity=int(r["quantity"]),
                        pnl=float(r["net_pnl"]) * 2.0,  # _summarize_portfolio scales by 0.5
                        return_pct=float(r["return_pct"]),
                        exit_reason="REBALANCE_EXIT",
                        strategy_name="R_XSEC_RS_MONTHLY_V3",
                        gross_pnl=float(r["gross_pnl"]) * 2.0,
                        execution_cost_inr=float(r["cost_inr"]) * 2.0,
                    ),
                )
            )
    return _summarize_portfolio(trades)


def run_phase4() -> Dict[str, Any]:
    bench_df, enriched_map = _load_universe_data()
    bench_reg = _bench_regime_series(bench_df)
    vix_df = _load_vix()

    ds = _collect_xsec_candidates_and_outcomes(bench_reg, vix_df, enriched_map)
    # Chronological splits strictly by exit_date_short for train (no future overlap into val/test!)
    train_df = ds[(ds["sig_date"] >= TRAIN_START) & (ds["exit_date_short"] <= TRAIN_END)].copy()
    val_df = ds[(ds["sig_date"] >= VAL_START) & (ds["exit_date_short"] <= VAL_END)].copy()
    test_df = ds[(ds["sig_date"] >= TEST_START) & (ds["sig_date"] <= TEST_END)].copy()

    X_train = train_df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_train = train_df["y_win"].to_numpy(dtype=int)
    X_val = val_df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_val = val_df["y_win"].to_numpy(dtype=int)
    X_test = test_df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_test = test_df["y_win"].to_numpy(dtype=int)

    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=42))])
    hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=30, random_state=42)
    lr.fit(X_train, y_train)
    hgb.fit(X_train, y_train)

    raw_val_p = 0.5 * lr.predict_proba(X_val)[:, 1] + 0.5 * hgb.predict_proba(X_val)[:, 1]
    raw_test_p = 0.5 * lr.predict_proba(X_test)[:, 1] + 0.5 * hgb.predict_proba(X_test)[:, 1]

    # Platt calibration fit strictly on Validation OOS predictions
    platt = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    platt.fit(raw_val_p.reshape(-1, 1), y_val)
    cal_val_p = platt.predict_proba(raw_val_p.reshape(-1, 1))[:, 1]
    cal_test_p = platt.predict_proba(raw_test_p.reshape(-1, 1))[:, 1]

    test_df["ml_prob"] = cal_test_p
    val_df["ml_prob"] = cal_val_p

    # Classification & Calibration metrics on Untouched Test
    auc_test = float(roc_auc_score(y_test, cal_test_p)) if len(np.unique(y_test)) > 1 else 0.5
    brier_test = float(brier_score_loss(y_test, cal_test_p))
    base_rate_test = float(np.mean(y_test))
    brier_null = base_rate_test * (1.0 - base_rate_test)
    brier_skill = (1.0 - brier_test / max(brier_null, 1e-6)) * 100.0
    ll_test = float(log_loss(y_test, cal_test_p))
    y_pred_bin = (cal_test_p >= 0.50).astype(int)
    prec_test = float(precision_score(y_test, y_pred_bin, zero_division=0))
    rec_test = float(recall_score(y_test, y_pred_bin, zero_division=0))
    prob_true, prob_pred = calibration_curve(y_test, cal_test_p, n_bins=5, strategy="quantile")
    ece_test = float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) else 0.0

    # 4-way Strategy Comparison on Untouched Test (2026) and Validation+Test (2025-2026)
    oos_all = pd.concat([val_df, test_df], ignore_index=True)

    comp_test = {
        "1_deterministic_baseline": _simulate_selected(test_df[test_df["rank"] <= 15], max_slots=10, rank_col="rank", ascending=True),
        "2_rule_filter_atr_rsi": _simulate_selected(test_df[(test_df["rank"] <= 15) & (test_df["atr_pct"] <= 4.0) & (test_df["rsi_14"] <= 75.0)], max_slots=10, rank_col="rank", ascending=True),
        "3_ml_filtered_p50": _simulate_selected(test_df[(test_df["rank"] <= 15) & (test_df["ml_prob"] >= 0.50)], max_slots=10, rank_col="rank", ascending=True),
        "4_ml_prob_ranked": _simulate_selected(test_df[test_df["rank"] <= 20], max_slots=10, rank_col="ml_prob", ascending=False),
    }
    comp_oos = {
        "1_deterministic_baseline": _simulate_selected(oos_all[oos_all["rank"] <= 15], max_slots=10, rank_col="rank", ascending=True),
        "2_rule_filter_atr_rsi": _simulate_selected(oos_all[(oos_all["rank"] <= 15) & (oos_all["atr_pct"] <= 4.0) & (oos_all["rsi_14"] <= 75.0)], max_slots=10, rank_col="rank", ascending=True),
        "3_ml_filtered_p50": _simulate_selected(oos_all[(oos_all["rank"] <= 15) & (oos_all["ml_prob"] >= 0.50)], max_slots=10, rank_col="rank", ascending=True),
        "4_ml_prob_ranked": _simulate_selected(oos_all[oos_all["rank"] <= 20], max_slots=10, rank_col="ml_prob", ascending=False),
    }

    ml_improves_baseline = (
        auc_test >= 0.55
        and brier_skill > 0.0
        and comp_test["3_ml_filtered_p50"]["expectancy_pct"] > comp_test["1_deterministic_baseline"]["expectancy_pct"]
        and comp_test["3_ml_filtered_p50"]["profit_factor"] > comp_test["1_deterministic_baseline"]["profit_factor"]
    )
    probability_reliable = len(y_test) >= 100 and auc_test >= 0.55 and brier_skill > 0.0 and ece_test <= 0.10

    payload = {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "dataset_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "test_classification_metrics": {
            "roc_auc": round(auc_test, 4),
            "precision_at_0_50": round(prec_test, 4),
            "recall_at_0_50": round(rec_test, 4),
            "brier_score": round(brier_test, 4),
            "brier_skill_pct": round(brier_skill, 2),
            "log_loss": round(ll_test, 4),
            "ece_5bin": round(ece_test, 4),
            "base_rate": round(base_rate_test, 4),
            "calibration_bins": [
                {"pred": round(float(p), 4), "actual": round(float(t), 4)}
                for p, t in zip(prob_pred, prob_true)
            ],
        },
        "untouched_test_comparison": comp_test,
        "oos_2025_2026_comparison": comp_oos,
        "ml_improves_baseline": ml_improves_baseline,
        "probability_reliable": probability_reliable,
        "ml_probability_display_policy": "CALIBRATED_PROBABILITY" if probability_reliable else "NULL (return None — insufficient discrimination/calibration)",
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Phase 4 — ML Integration Evaluation Report (`R_XSEC_RS_MONTHLY_V3`)",
        "",
        f"- **Generated:** `{payload['generated_at']}`",
        f"- **Samples:** Train `{len(train_df)}` | Validation `{len(val_df)}` | Untouched Test `{len(test_df)}`",
        f"- **Untouched Test ML Metrics:** ROC-AUC `{auc_test:.4f}` | Precision `{prec_test:.3f}` | Recall `{rec_test:.3f}` | Brier `{brier_test:.4f}` (Skill `{brier_skill:+.2f}%`) | LogLoss `{ll_test:.4f}` | ECE `{ece_test:.4f}`",
        "",
        "## 1. Four-Way Strategy Comparison (Untouched Test: `2026-01-26 → 2026-12-24`)",
        "",
        "| Variant | Trades | Win% | PF | Net Exp% | Net Return% | Max DD% |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, m in comp_test.items():
        lines.append(f"| {k} | {m['trades']} | {m['win_rate_pct']:.1f}% | {m['profit_factor']:.2f} | {m['expectancy_pct']:+.2f}% | {m['net_return_pct']:+.2f}% | {m['max_drawdown_pct']:.2f}% |")

    lines.extend(["", "## 2. Four-Way Comparison (Combined OOS: `2025–2026`)", "", "| Variant | Trades | Win% | PF | Net Exp% | Net Return% | Max DD% |", "|---|---|---|---|---|---|---|"])
    for k, m in comp_oos.items():
        lines.append(f"| {k} | {m['trades']} | {m['win_rate_pct']:.1f}% | {m['profit_factor']:.2f} | {m['expectancy_pct']:+.2f}% | {m['net_return_pct']:+.2f}% | {m['max_drawdown_pct']:.2f}% |")

    lines.extend(
        [
            "",
            "## 3. Verdict & Probability Policy",
            "",
            f"- **ML Improves Deterministic Baseline:** `{ml_improves_baseline}`",
            f"- **Probability Reliable:** `{probability_reliable}`",
            f"- **Displayed Probability Policy:** `{payload['ml_probability_display_policy']}`",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_phase4()
    print("Phase 4 AUC:", res["test_classification_metrics"]["roc_auc"], "Improves baseline:", res["ml_improves_baseline"], "Prob reliable:", res["probability_reliable"])
