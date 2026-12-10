"""Tabular ML Models: XGBoost, LightGBM, CatBoost, Random Forest & Logistic Regression."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import get_settings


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
    oof_calibrated_probs: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    calibration_method: str = "uncalibrated"
    brier_before_cal: float = 0.25
    expected_calibration_error: float = 0.0
    reliability_curve: List[Dict[str, Any]] = field(default_factory=list)
    fold_models: List[Tuple[Any, np.ndarray]] = field(default_factory=list)


def purged_embargoed_splits(
    n_samples: int,
    n_splits: int = 4,
    purge_gap: int = 5,
    embargo_gap: int = 5,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield chronological (train_idx, val_idx) respecting purge_gap before & embargo_gap >= holding period."""
    eff_purge = max(1, int(purge_gap))
    eff_embargo = max(eff_purge, int(embargo_gap))
    fold_size = n_samples // (n_splits + 1)
    if fold_size < 12:
        return
    indices = np.arange(n_samples)
    for k in range(1, n_splits + 1):
        raw_val_start = k * fold_size
        val_end = min(n_samples, (k + 1) * fold_size) if k < n_splits else n_samples
        train_end = max(0, raw_val_start - eff_purge)
        val_start = raw_val_start + min(eff_embargo, max(0, (val_end - raw_val_start) // 3))
        if train_end >= 20 and (val_end - val_start) >= 8:
            yield indices[:train_end], indices[val_start:val_end]


def compute_reliability_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int | None = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Compute calibration reliability curve bins and Expected Calibration Error (ECE)."""
    bins_cnt = max(3, int(n_bins or get_settings().ML_CALIBRATION_BINS))
    if len(y_true) == 0 or len(probs) != len(y_true):
        return [], 0.0
    edges = np.linspace(0.0, 1.0, bins_cnt + 1)
    curve: List[Dict[str, Any]] = []
    ece = 0.0
    n = len(y_true)
    for idx in range(bins_cnt):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (probs >= lo) & (probs <= hi if idx == bins_cnt - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(probs[mask]))
        obs_f = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(mean_p - obs_f)
        curve.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_pred_prob": round(mean_p, 4),
                "observed_freq": round(obs_f, 4),
            }
        )
    return curve, round(float(ece), 4)


def calibrate_oof_probabilities(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    oof_mask: np.ndarray,
    raw_p: float,
) -> Dict[str, Any]:
    """Compare Platt sigmoid vs Isotonic strictly out-of-sample, calibrate predictions & emit reliability curve."""
    raw_clipped = float(np.clip(raw_p, 0.01, 0.99))
    oof_cal = np.clip(oof_probs.copy(), 0.01, 0.99)

    valid_idx = np.where(oof_mask)[0]
    if len(valid_idx) < 25 or len(np.unique(y_true[valid_idx])) < 2:
        brier = (
            float(brier_score_loss(y_true[valid_idx], oof_cal[valid_idx]))
            if len(valid_idx) >= 5 and len(np.unique(y_true[valid_idx])) >= 2
            else 0.25
        )
        curve, ece = compute_reliability_curve(y_true[valid_idx], oof_cal[valid_idx]) if len(valid_idx) >= 5 else ([], 0.0)
        return {
            "latest_calibrated": raw_clipped,
            "oof_calibrated": oof_cal,
            "method": "uncalibrated",
            "is_calibrated": False,
            "brier_before": round(brier, 4),
            "brier_after": round(brier, 4),
            "ece": ece,
            "reliability_curve": curve,
        }

    p_valid = oof_probs[valid_idx]
    y_valid = y_true[valid_idx]
    brier_before = float(brier_score_loss(y_valid, np.clip(p_valid, 0.01, 0.99)))

    # Chronological inner split (65% fit calibrator, 35% compare Platt vs Isotonic OOS Brier)
    split = max(15, int(len(valid_idx) * 0.65))
    chosen = "platt"
    if len(valid_idx) - split >= 10 and len(np.unique(y_valid[:split])) == 2 and len(np.unique(y_valid[split:])) == 2:
        try:
            platt_cv = LogisticRegression(C=1.0, max_iter=200).fit(p_valid[:split].reshape(-1, 1), y_valid[:split])
            p_platt_val = np.clip(platt_cv.predict_proba(p_valid[split:].reshape(-1, 1))[:, 1], 0.01, 0.99)
            b_platt = float(brier_score_loss(y_valid[split:], p_platt_val))

            iso_cv = IsotonicRegression(out_of_bounds="clip").fit(p_valid[:split], y_valid[:split])
            p_iso_val = np.clip(iso_cv.predict(p_valid[split:]), 0.01, 0.99)
            b_iso = float(brier_score_loss(y_valid[split:], p_iso_val))

            if b_iso + 0.002 < b_platt:
                chosen = "isotonic"
        except Exception:
            chosen = "platt"

    try:
        if chosen == "isotonic":
            cal_full = IsotonicRegression(out_of_bounds="clip").fit(p_valid, y_valid)
            oof_valid_cal = np.clip(cal_full.predict(p_valid), 0.01, 0.99)
            latest_cal = float(np.clip(cal_full.predict(np.array([raw_clipped]))[0], 0.01, 0.99))
        else:
            cal_full = LogisticRegression(C=1.0, max_iter=200).fit(p_valid.reshape(-1, 1), y_valid)
            oof_valid_cal = np.clip(cal_full.predict_proba(p_valid.reshape(-1, 1))[:, 1], 0.01, 0.99)
            latest_cal = float(np.clip(cal_full.predict_proba(np.array([[raw_clipped]]))[0, 1], 0.01, 0.99))
        oof_cal[valid_idx] = oof_valid_cal
        brier_after = float(brier_score_loss(y_valid, oof_valid_cal))
        curve, ece = compute_reliability_curve(y_valid, oof_valid_cal)
        return {
            "latest_calibrated": round(latest_cal, 4),
            "oof_calibrated": oof_cal,
            "method": chosen,
            "is_calibrated": True,
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
            "ece": ece,
            "reliability_curve": curve,
        }
    except Exception:
        curve, ece = compute_reliability_curve(y_valid, np.clip(p_valid, 0.01, 0.99))
        return {
            "latest_calibrated": raw_clipped,
            "oof_calibrated": oof_cal,
            "method": "uncalibrated",
            "is_calibrated": False,
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_before, 4),
            "ece": ece,
            "reliability_curve": curve,
        }


def _calibrate_prob(oof_probs: np.ndarray, y_true: np.ndarray, oof_mask: np.ndarray, raw_p: float) -> tuple[float, bool]:
    """Backward-compatible helper delegating to OOS Platt-vs-Isotonic selector."""
    res = calibrate_oof_probabilities(oof_probs, y_true, oof_mask, raw_p)
    return float(res["latest_calibrated"]), bool(res["is_calibrated"])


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
                    n_jobs=1,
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
                    thread_count=1,
                    allow_writing_files=False,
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
        embargo_gap: int | None = None,
        fast_mode: bool = False,
        n_splits: int | None = None,
    ) -> Dict[str, TabularModelEval]:
        """Run expanding-window purged + embargoed chronological CV with Platt/Isotonic calibration.

        ``n_splits`` overrides the fold count.  More folds mean a shorter unscored warm-up at
        the start of the sample, because the first block has to be held back as initial
        training data.  The default is unchanged, so the live path keeps its behaviour.
        """
        n = len(X)
        eff_gap = max(1, int(purge_gap))
        eff_embargo = max(eff_gap, int(embargo_gap if embargo_gap is not None else get_settings().ML_EMBARGO_BARS))
        n_splits = int(n_splits) if n_splits else (2 if fast_mode else min(4, max(2, n // 35)))
        splits = list(purged_embargoed_splits(n, n_splits=n_splits, purge_gap=eff_gap, embargo_gap=eff_embargo))
        if not splits and n >= 40:
            splits = list(purged_embargoed_splits(n, n_splits=2, purge_gap=eff_gap, embargo_gap=eff_embargo))
        y_arr = y.to_numpy(dtype=int)

        factories = self._model_factories()
        if fast_mode:
            factories = [f for f in factories if f[0] in ("xgboost", "lightgbm", "logistic_regression")]

        results: Dict[str, TabularModelEval] = {}
        for name, family, factory in factories:
            oof_probs = np.full(n, 0.5, dtype=float)
            oof_mask = np.zeros(n, dtype=bool)
            fold_models: List[Tuple[Any, np.ndarray]] = []

            for tr_idx, val_idx in splits:
                if len(tr_idx) < 20 or y.iloc[tr_idx].nunique() < 2:
                    continue
                fold_model = factory()
                fold_model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
                oof_probs[val_idx] = fold_model.predict_proba(X.iloc[val_idx])[:, 1]
                oof_mask[val_idx] = True
                if not fast_mode and name == "xgboost":
                    fold_models.append((fold_model, val_idx))

            if oof_mask.sum() >= 15 and len(np.unique(y_arr[oof_mask])) == 2:
                acc = float(accuracy_score(y_arr[oof_mask], (oof_probs[oof_mask] >= 0.5).astype(int)))
                auc = float(roc_auc_score(y_arr[oof_mask], oof_probs[oof_mask]))
            else:
                acc, auc = 0.5, 0.5

            final_model = factory()
            final_model.fit(X, y)
            raw_latest = float(final_model.predict_proba(X_latest)[0, 1])
            cal_res = calibrate_oof_probabilities(oof_probs, y_arr, oof_mask, raw_latest)

            results[name] = TabularModelEval(
                name=name,
                family=family,
                oof_probs=oof_probs,
                oof_mask=oof_mask,
                accuracy=round(acc, 4),
                roc_auc=round(auc, 4),
                brier_score=float(cal_res["brier_after"]),
                latest_prob_raw=round(raw_latest, 4),
                latest_prob_calibrated=float(cal_res["latest_calibrated"]),
                fitted_model=final_model,
                is_calibrated=bool(cal_res["is_calibrated"]),
                oof_calibrated_probs=cal_res["oof_calibrated"],
                calibration_method=str(cal_res["method"]),
                brier_before_cal=float(cal_res["brier_before"]),
                expected_calibration_error=float(cal_res["ece"]),
                reliability_curve=list(cal_res["reliability_curve"]),
                fold_models=fold_models,
            )
        return results
