"""Causal SMC Feature Block Ablation Script (M1).

Compares walk-forward out-of-sample ROC-AUC, PR-AUC, and Brier score with and
without the 5 causal SMC columns on the TRAIN/VAL slice only.
No model promotion, no registry writes, and no tuning on the TEST slice.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from app.engines.ml.features import FEATURE_COLUMNS, FeatureEngineer
from app.engines.technical.indicators import TechnicalIndicatorsEngine

CAUSAL_SMC_COLS = [
    "causal_bos_flag",
    "causal_choch_flag",
    "causal_sweep_score",
    "causal_ob_proximity",
    "causal_fvg_imbalance",
]


def _evaluate_feature_set(
    X: pd.DataFrame,
    y: pd.Series,
    cols: List[str],
    embargo_bars: int = 10,
    n_splits: int = 4,
) -> Dict[str, float]:
    from lightgbm import LGBMClassifier

    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs: List[float] = []
    pr_aucs: List[float] = []
    briers: List[float] = []

    X_sub = X[cols].ffill().fillna(0.0)
    for train_idx, val_idx in tscv.split(X_sub):
        if len(train_idx) <= embargo_bars:
            continue
        tr_end = train_idx[-1] - embargo_bars
        tr_slice = train_idx[train_idx <= tr_end]
        if len(tr_slice) < 50 or y.iloc[val_idx].nunique() < 2 or y.iloc[tr_slice].nunique() < 2:
            continue
        clf = LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1)
        clf.fit(X_sub.iloc[tr_slice], y.iloc[tr_slice])
        probs = clf.predict_proba(X_sub.iloc[val_idx])[:, 1]
        y_val = y.iloc[val_idx]
        aucs.append(float(roc_auc_score(y_val, probs)))
        pr_aucs.append(float(average_precision_score(y_val, probs)))
        briers.append(float(brier_score_loss(y_val, probs)))

    return {
        "roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "pr_auc": float(np.mean(pr_aucs)) if pr_aucs else float("nan"),
        "brier": float(np.mean(briers)) if briers else float("nan"),
        "folds": len(aucs),
    }


def run_ablation(csv_path: Path, horizon: str = "short_term", test_fraction: float = 0.2) -> Dict[str, Dict[str, float]]:
    raw = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    # Hold out final TEST slice untouched (no tuning or ablation on TEST)
    cutoff = int(len(raw) * (1.0 - test_fraction))
    train_val_raw = raw.iloc[:cutoff].copy()

    enriched = TechnicalIndicatorsEngine().compute_dataframe(train_val_raw)
    fe = FeatureEngineer()
    X, y_dir, _, _, _ = fe.prepare_supervised_dataset(enriched, horizon=horizon, feature_columns=FEATURE_COLUMNS)

    with_smc = FEATURE_COLUMNS
    without_smc = [c for c in FEATURE_COLUMNS if c not in CAUSAL_SMC_COLS]
    return {
        "with_causal_smc": _evaluate_feature_set(X, y_dir, with_smc),
        "without_causal_smc": _evaluate_feature_set(X, y_dir, without_smc),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal SMC feature block ablation (no promotion).")
    parser.add_argument("--csv", type=Path, required=True, help="Path to OHLCV CSV for a symbol.")
    parser.add_argument("--horizon", default="short_term")
    args = parser.parse_args()
    results = run_ablation(args.csv, horizon=args.horizon)
    for name, metrics in results.items():
        print(f"{name}: {metrics}")


if __name__ == "__main__":
    main()
