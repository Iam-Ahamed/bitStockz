"""Meta-labeler models: P(target hit before stop | strategy candidate).

Trained **only on candidate bars** produced by the rule-based strategy layer, with
sample-uniqueness weights so overlapping triple-barrier labels do not over-count the
evidence.  One model per side (long / short) because the two candidate populations have
different base rates and different feature/label relationships.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import get_settings
from app.engines.ml.models_tabular import calibrate_oof_probabilities, purged_embargoed_splits


@dataclass
class MetaLabelEval:
    """Out-of-sample evaluation of one meta-label model family on candidate bars."""

    name: str
    side: str  # long | short
    oof_probs: np.ndarray
    oof_mask: np.ndarray
    accuracy: float
    roc_auc: float
    brier_score: float
    latest_prob_raw: float
    latest_prob_calibrated: float
    fitted_model: Any
    is_calibrated: bool = False
    calibration_method: str = "uncalibrated"
    brier_before_cal: float = 0.25
    expected_calibration_error: float = 0.0
    reliability_curve: List[Dict[str, Any]] = field(default_factory=list)
    n_train: int = 0
    n_oof: int = 0
    n_candidates: int = 0
    positive_rate: float = 0.0
    precision_at_k: float = 0.0
    log_loss: float = 0.0
    bucket_expectancy: List[Dict[str, Any]] = field(default_factory=list)


def _model_factories() -> List[Tuple[str, Callable[[], Any]]]:
    """Small, heavily regularised models: candidate sets are far smaller than bar sets."""
    return [
        (
            "xgboost",
            lambda: XGBClassifier(
                n_estimators=60,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.9,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            ),
        ),
        (
            "lightgbm",
            lambda: LGBMClassifier(
                n_estimators=60,
                learning_rate=0.05,
                max_depth=3,
                num_leaves=7,
                min_child_samples=15,
                subsample=0.9,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            ),
        ),
        (
            "logistic_regression",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.25, max_iter=400, random_state=42)),
                ]
            ),
        ),
    ]


def _fit(model: Any, X: pd.DataFrame, y: np.ndarray, w: Optional[np.ndarray]) -> Any:
    """Fit with sample-uniqueness weights when they are available."""
    if w is not None and len(w) == len(y) and float(np.sum(w)) > 0:
        try:
            model.fit(X, y, sample_weight=w)
            return model
        except TypeError:  # pragma: no cover - estimator without sample_weight support
            pass
        except ValueError:
            # sklearn Pipelines need the weight routed to the final step.
            try:
                model.fit(X, y, clf__sample_weight=w)
                return model
            except Exception:
                pass
    model.fit(X, y)
    return model


def precision_at_k(y_true: np.ndarray, probs: np.ndarray, k: int = 10) -> float:
    """Precision of the ``k`` highest-probability predictions (0.0 when not enough samples)."""
    mask = np.isfinite(probs) & np.isfinite(y_true)
    y_true = y_true[mask]
    probs = probs[mask]
    if len(probs) == 0 or k <= 0:
        return 0.0
    take = min(int(k), len(probs))
    order = np.argsort(-probs)[:take]
    return round(float(np.mean(y_true[order])), 4)


def expectancy_by_bucket(
    y_true: np.ndarray,
    probs: np.ndarray,
    reward: float = 1.5,
    risk: float = 1.0,
    cost: float = 0.10,
    n_buckets: int = 5,
) -> List[Dict[str, Any]]:
    """Expected value per unit of risk inside each probability bucket.

    ``EV = p*reward - (1-p)*risk - cost`` expressed in units of risk (1.0 = one stop away).
    """
    mask = np.isfinite(probs) & np.isfinite(y_true)
    y_true = y_true[mask]
    probs = probs[mask]
    if len(probs) == 0:
        return []
    edges = np.linspace(0.0, 1.0, max(2, int(n_buckets)) + 1)
    rows: List[Dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        sel = (probs >= lo) & (probs < hi) if i < len(edges) - 2 else (probs >= lo) & (probs <= hi)
        cnt = int(np.sum(sel))
        if cnt == 0:
            continue
        p_mean = float(np.mean(probs[sel]))
        obs = float(np.mean(y_true[sel]))
        ev = p_mean * reward - (1.0 - p_mean) * risk - cost
        rows.append(
            {
                "prob_low": round(lo, 2),
                "prob_high": round(hi, 2),
                "samples": cnt,
                "mean_pred_prob": round(p_mean, 4),
                "observed_hit_rate": round(obs, 4),
                "ev_per_unit_risk": round(ev, 4),
            }
        )
    return rows


class MetaLabelModelSuite:
    """Purged, embargoed, sample-weighted meta-label models for one side."""

    def fit_and_evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        weights: pd.Series,
        X_latest: pd.DataFrame,
        side: str = "long",
        purge_gap: int = 5,
        embargo_gap: Optional[int] = None,
        fast_mode: bool = False,
    ) -> Dict[str, MetaLabelEval]:
        """Train one model family per candidate on candidate bars only."""
        settings = get_settings()
        n = len(X)
        eff_gap = max(1, int(purge_gap))
        eff_embargo = max(eff_gap, int(embargo_gap if embargo_gap is not None else settings.ML_EMBARGO_BARS))
        n_splits = 2 if fast_mode else min(4, max(2, n // 25))
        splits = list(purged_embargoed_splits(n, n_splits=n_splits, purge_gap=eff_gap, embargo_gap=eff_embargo))
        if not splits and n >= 30:
            splits = list(purged_embargoed_splits(n, n_splits=2, purge_gap=eff_gap, embargo_gap=eff_embargo))

        y_arr = y.to_numpy(dtype=int)
        w_arr = weights.to_numpy(dtype=float) if weights is not None else np.ones(n, dtype=float)
        positive_rate = float(np.mean(y_arr)) if n else 0.0

        factories = _model_factories()
        if fast_mode:
            factories = [f for f in factories if f[0] in ("xgboost", "logistic_regression")]

        results: Dict[str, MetaLabelEval] = {}
        degenerate = len(np.unique(y_arr)) < 2
        for name, factory in factories:
            if degenerate:
                # A single-class candidate set carries no learnable signal: report the base
                # rate honestly instead of raising or inventing a fitted model.
                base_rate = float(np.mean(y_arr)) if n else 0.5
                results[name] = MetaLabelEval(
                    name=name,
                    side=side,
                    oof_probs=np.full(n, base_rate, dtype=float),
                    oof_mask=np.zeros(n, dtype=bool),
                    accuracy=0.5,
                    roc_auc=0.5,
                    brier_score=float(base_rate * (1 - base_rate)),
                    latest_prob_raw=round(base_rate, 4),
                    latest_prob_calibrated=round(base_rate, 4),
                    fitted_model=None,
                    is_calibrated=False,
                    calibration_method="uncalibrated",
                    brier_before_cal=float(base_rate * (1 - base_rate)),
                    expected_calibration_error=0.0,
                    reliability_curve=[],
                    n_train=int(n),
                    n_oof=0,
                    n_candidates=int(n),
                    positive_rate=round(base_rate, 4),
                    precision_at_k=0.0,
                    log_loss=0.25,
                    bucket_expectancy=[],
                )
                continue

            oof_probs = np.full(n, 0.5, dtype=float)
            oof_mask = np.zeros(n, dtype=bool)
            for tr_idx, val_idx in splits:
                if len(tr_idx) < 20 or len(np.unique(y_arr[tr_idx])) < 2:
                    continue
                fold = factory()
                _fit(fold, X.iloc[tr_idx], y_arr[tr_idx], w_arr[tr_idx])
                oof_probs[val_idx] = fold.predict_proba(X.iloc[val_idx])[:, 1]
                oof_mask[val_idx] = True

            if oof_mask.sum() >= 15 and len(np.unique(y_arr[oof_mask])) == 2:
                acc = float(accuracy_score(y_arr[oof_mask], (oof_probs[oof_mask] >= 0.5).astype(int)))
                auc = float(roc_auc_score(y_arr[oof_mask], oof_probs[oof_mask]))
            else:
                acc, auc = 0.5, 0.5

            final_model = factory()
            _fit(final_model, X, y_arr, w_arr)
            raw_latest = float(final_model.predict_proba(X_latest)[0, 1])
            cal = calibrate_oof_probabilities(oof_probs, y_arr, oof_mask, raw_latest)

            valid = np.where(oof_mask)[0]
            oof_cal = np.asarray(cal["oof_calibrated"], dtype=float)
            ll = 0.25
            if len(valid) >= 10 and len(np.unique(y_arr[valid])) == 2:
                clipped = np.clip(oof_cal[valid], 1e-6, 1 - 1e-6)
                ll = float(-np.mean(y_arr[valid] * np.log(clipped) + (1 - y_arr[valid]) * np.log(1 - clipped)))
            else:
                ll = 0.25

            results[name] = MetaLabelEval(
                name=name,
                side=side,
                oof_probs=oof_probs,
                oof_mask=oof_mask,
                accuracy=round(acc, 4),
                roc_auc=round(auc, 4),
                brier_score=float(cal["brier_after"]),
                latest_prob_raw=round(raw_latest, 4),
                latest_prob_calibrated=float(cal["latest_calibrated"]),
                fitted_model=final_model,
                is_calibrated=bool(cal["is_calibrated"]),
                calibration_method=str(cal["method"]),
                brier_before_cal=float(cal["brier_before"]),
                expected_calibration_error=float(cal["ece"]),
                reliability_curve=list(cal["reliability_curve"]),
                n_train=int(n),
                n_oof=int(oof_mask.sum()),
                n_candidates=int(n),
                positive_rate=round(positive_rate, 4),
                precision_at_k=precision_at_k(y_arr[oof_mask], oof_cal[oof_mask], k=10) if oof_mask.any() else 0.0,
                log_loss=round(ll, 4),
                bucket_expectancy=expectancy_by_bucket(
                    y_arr[oof_mask], oof_cal[oof_mask], n_buckets=settings.ML_CALIBRATION_BINS
                )
                if oof_mask.any()
                else [],
            )
        return results
