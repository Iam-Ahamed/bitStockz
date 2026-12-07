"""Tabular ML Models: XGBoost, LightGBM, CatBoost, Random Forest & Logistic Regression."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


@dataclass
class TabularModelEval:
    """Chronological out-of-sample evaluation & fitted estimator for a single model family."""

    name: str
    family: str  # tree | linear
    oof_probs: np.ndarray
    oof_mask: np.ndarray
    accuracy: float
    roc_auc: float
    brier_score: float
    latest_prob_raw: float
    latest_prob_calibrated: float
    fitted_model: Any
    is_calibrated: bool = False


def _calibrate_prob(oof_probs: np.ndarray, y_true: np.ndarray, oof_mask: np.ndarray, raw_p: float) -> tuple[float, bool]:
    """Apply Platt sigmoid calibration on out-of-sample predictions when valid."""
    if oof_mask.sum() < 25 or len(np.unique(y_true[oof_mask])) < 2:
        return float(np.clip(raw_p, 0.01, 0.99)), False
    try:
        cal = LogisticRegression(C=1.0, max_iter=200)
        p_oof = oof_probs[oof_mask].reshape(-1, 1)
        cal.fit(p_oof, y_true[oof_mask])
        calibrated = float(cal.predict_proba(np.array([[raw_p]]))[0, 1])
        return float(np.clip(calibrated, 0.01, 0.99)), True
    except Exception:
        return float(np.clip(raw_p, 0.01, 0.99)), False


class TabularModelSuite:
    """Trains, chronologically validates & calibrates XGBoost, LightGBM, CatBoost, RF & LogReg."""

    @staticmethod
    def _model_factories() -> List[tuple[str, str, Callable[[], Any]]]:
        return [
            (
                "xgboost",
                "tree",
                lambda: XGBClassifier(
                    n_estimators=90,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
            (
                "lightgbm",
                "tree",
                lambda: LGBMClassifier(
                    n_estimators=90,
                    learning_rate=0.05,
                    max_depth=4,
                    num_leaves=15,
                    min_child_samples=10,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=42,
                    verbose=-1,
                ),
            ),
            (
                "catboost",
                "tree",
                lambda: CatBoostClassifier(
                    iterations=110,
                    learning_rate=0.05,
                    depth=4,
                    random_seed=42,
                    verbose=0,
                ),
            ),
            (
                "random_forest",
                "tree",
                lambda: RandomForestClassifier(
                    n_estimators=120,
                    max_depth=6,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
            (
                "logistic_regression",
                "linear",
                lambda: Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42)),
                    ]
                ),
            ),
        ]

    def fit_and_evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_latest: pd.DataFrame,
        purge_gap: int = 5,
        fast_mode: bool = False,
    ) -> Dict[str, TabularModelEval]:
        """Run expanding-window chronological TimeSeriesSplit with horizon purge gap."""
        n = len(X)
        eff_gap = max(1, int(purge_gap))
        n_splits = 2 if fast_mode else min(4, max(2, n // 35))
        # Ensure splits remain feasible alongside purge_gap
        while n_splits > 2 and (n // (n_splits + 1)) <= eff_gap + 10:
            n_splits -= 1
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=min(eff_gap, max(1, n // 10)))
        y_arr = y.to_numpy(dtype=int)

        factories = self._model_factories()
        if fast_mode:
            factories = [f for f in factories if f[0] in ("xgboost", "lightgbm", "logistic_regression")]

        results: Dict[str, TabularModelEval] = {}
        for name, family, factory in factories:
            oof_probs = np.full(n, 0.5, dtype=float)
            oof_mask = np.zeros(n, dtype=bool)

            for tr_idx, val_idx in tscv.split(X):
                if len(tr_idx) < 20 or y.iloc[tr_idx].nunique() < 2:
                    continue
                fold_model = factory()
                fold_model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
                oof_probs[val_idx] = fold_model.predict_proba(X.iloc[val_idx])[:, 1]
                oof_mask[val_idx] = True

            if oof_mask.sum() >= 15 and len(np.unique(y_arr[oof_mask])) == 2:
                acc = float(accuracy_score(y_arr[oof_mask], (oof_probs[oof_mask] >= 0.5).astype(int)))
                auc = float(roc_auc_score(y_arr[oof_mask], oof_probs[oof_mask]))
                brier = float(brier_score_loss(y_arr[oof_mask], oof_probs[oof_mask]))
            else:
                acc, auc, brier = 0.5, 0.5, 0.25

            final_model = factory()
            final_model.fit(X, y)
            raw_latest = float(final_model.predict_proba(X_latest)[0, 1])
            cal_latest, is_cal = _calibrate_prob(oof_probs, y_arr, oof_mask, raw_latest)

            results[name] = TabularModelEval(
                name=name,
                family=family,
                oof_probs=oof_probs,
                oof_mask=oof_mask,
                accuracy=round(acc, 4),
                roc_auc=round(auc, 4),
                brier_score=round(brier, 4),
                latest_prob_raw=round(raw_latest, 4),
                latest_prob_calibrated=round(cal_latest, 4),
                fitted_model=final_model,
                is_calibrated=is_cal,
            )
        return results
