"""Model Monitoring Engine computing Population Stability Index (PSI) and calibration drift."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_score, recall_score


class ModelMonitoringEngine:
    """Detects feature distribution drift between training baseline and live market window."""

    @staticmethod
    def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
        """Compute Population Stability Index (PSI); > 0.25 indicates significant drift."""
        exp_clean = expected.dropna().to_numpy(dtype=float)
        act_clean = actual.dropna().to_numpy(dtype=float)
        if len(exp_clean) < 20 or len(act_clean) < 10:
            return 0.0

        quantiles = np.linspace(0, 100, bins + 1)
        breakpoints = np.unique(np.percentile(exp_clean, quantiles))
        if len(breakpoints) < 3:
            return 0.0

        exp_counts, _ = np.histogram(exp_clean, bins=breakpoints)
        act_counts, _ = np.histogram(act_clean, bins=breakpoints)

        exp_pct = np.clip(exp_counts / max(len(exp_clean), 1), 1e-4, 1.0)
        act_pct = np.clip(act_counts / max(len(act_clean), 1), 1e-4, 1.0)

        psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
        return round(float(psi), 4)

    def evaluate_feature_drift(
        self, baseline_df: pd.DataFrame, recent_df: pd.DataFrame
    ) -> Dict[str, object]:
        """Check drift across shared numeric feature columns."""
        common_cols = [c for c in baseline_df.columns if c in recent_df.columns]
        psi_by_feature: Dict[str, float] = {}
        for col in common_cols:
            if pd.api.types.is_numeric_dtype(baseline_df[col]):
                psi_by_feature[col] = self.calculate_psi(baseline_df[col], recent_df[col])

        max_psi = max(psi_by_feature.values()) if psi_by_feature else 0.0
        status = "RETRAIN_RECOMMENDED" if max_psi >= 0.25 else ("WATCH" if max_psi >= 0.1 else "HEALTHY")
        return {
            "status": status,
            "max_psi": round(max_psi, 4),
            "feature_psi": psi_by_feature,
        }

    @staticmethod
    def compute_live_performance_metrics(
        y_true: List[int],
        y_prob: List[float],
        model_agreements: Optional[List[float]] = None,
        baseline_accuracy: float = 0.52,
    ) -> Dict[str, Any]:
        """Compute live classification, probability calibration, Brier score & performance drift."""
        n = len(y_true)
        avg_agree = round(float(np.mean(model_agreements)), 4) if model_agreements else 0.0
        if n == 0:
            return {
                "samples_evaluated": 0,
                "prediction_accuracy": None,
                "calibration_error_ece": None,
                "brier_score": None,
                "precision": None,
                "recall": None,
                "model_agreement": avg_agree,
                "baseline_accuracy": baseline_accuracy,
                "performance_drift": 0.0,
                "performance_drift_detected": False,
                "note": "Awaiting mature prediction horizon completions for verified outcome scoring.",
            }

        yt = np.asarray(y_true, dtype=int)
        yp = np.clip(np.asarray(y_prob, dtype=float), 0.001, 0.999)
        y_pred = (yp >= 0.5).astype(int)

        acc = round(float(np.mean(y_pred == yt)), 4)
        brier = round(float(brier_score_loss(yt, yp)), 4)
        prec = round(float(precision_score(yt, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(yt, y_pred, zero_division=0)), 4)

        # 5-bin Expected Calibration Error (ECE)
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for b_idx in range(len(bins) - 1):
            mask = (yp >= bins[b_idx]) & (yp <= bins[b_idx + 1] if b_idx == len(bins) - 2 else yp < bins[b_idx + 1])
            if np.any(mask):
                ece += (np.sum(mask) / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))

        drift_delta = round(baseline_accuracy - acc, 4)
        drift_detected = n >= 8 and drift_delta >= 0.12

        return {
            "samples_evaluated": n,
            "prediction_accuracy": acc,
            "calibration_error_ece": round(float(ece), 4),
            "brier_score": brier,
            "precision": prec,
            "recall": rec,
            "model_agreement": avg_agree,
            "baseline_accuracy": round(baseline_accuracy, 4),
            "performance_drift": drift_delta,
            "performance_drift_detected": drift_detected,
            "note": f"Computed strictly across {n} verified outcomes after prediction horizon completion.",
        }
