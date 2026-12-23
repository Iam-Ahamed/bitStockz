"""Ensemble Intelligence Engine: Regime-Weighted, Calibrated Multi-Model ML Predictor."""

import copy
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBClassifier

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.ai_indicators import compute_custom_ai_indicators
from app.engines.ml.features import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION, FeatureEngineer, REGIME_CODE_MAP
from app.engines.ml.meta_labeling import (
    BEARISH,
    BULLISH,
    build_meta_label_dataset,
    horizon_barrier_geometry,
)
from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
from app.engines.ml.models_meta import MetaLabelModelSuite
from app.engines.ml.models_sequence import SequenceModelRunner
from app.engines.ml.models_tabular import (
    TabularModelSuite,
    apply_regime_calibrator,
    calibrate_oof_probabilities,
    purged_embargoed_splits,
)

logger = get_logger(__name__)


class MLPredictionEngine:
    """End-to-end chronological ML pipeline with calibration, regime weighting, SHAP & readiness gates."""

    MIN_SAMPLES_FOR_PRODUCTION = 120
    MIN_OOF_AUC_FOR_PRODUCTION = 0.52

    def __init__(
        self,
        feature_engineer: Optional[FeatureEngineer] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.tabular_suite = TabularModelSuite()
        self.meta_suite = MetaLabelModelSuite()
        self.sequence_runner = SequenceModelRunner()
        self.regime_detector = QuantitativeRegimeDetector()
        self.model_manager = model_manager or ModelManager()
        # Predictions for identical bars (same symbol, horizon, last bar) are deterministic
        # because every estimator uses a fixed random_state. Reuse them for a short window so
        # one screener pass does not retrain 50-500 ensembles per refresh.
        self._predict_cache: Dict[tuple, tuple[float, Dict[str, Any]]] = {}
        self._predict_cache_lock = threading.Lock()

    PREDICTION_CACHE_TTL_SECONDS = 300.0
    PREDICTION_CACHE_MAX_ENTRIES = 512

    def clear_prediction_cache(self) -> int:
        """Drop cached predictions (called when a data refresh changes the input bars)."""
        with self._predict_cache_lock:
            n = len(self._predict_cache)
            self._predict_cache.clear()
        return n

    # -------------------------------------------------------------- meta-labeling

    def _fit_meta_labeler(
        self,
        enriched_df: pd.DataFrame,
        X: pd.DataFrame,
        X_latest: pd.DataFrame,
        candidate_series: Optional[pd.Series],
        horizon: str,
        purge_gap: int,
        embargo_gap: int,
        fast_mode: bool,
    ) -> Dict[str, Any]:
        """Train the candidate-only meta-labeler and report P(target before stop) per side.

        Returns a dictionary with a ``status`` key.  ``status`` is one of
        ``no_candidates`` / ``insufficient_candidates`` / ``validated`` / ``not_validated``.
        The gate in :class:`~app.engines.signals.generator.SignalGenerationEngine` only acts
        on ``validated``, so a thin candidate set can never silently block every signal.
        """
        settings = get_settings()
        min_candidates = int(settings.MIN_META_CANDIDATES)

        if candidate_series is None or len(candidate_series) == 0:
            return {
                "status": "no_candidates",
                "reason": "No strategy candidate series was supplied for meta-labeling.",
                "horizon": horizon,
                "bullish_probability": None,
                "bearish_probability": None,
            }

        geometry = horizon_barrier_geometry(horizon)
        ds = build_meta_label_dataset(enriched_df, X, candidate_series, geometry)

        # Restrict the training frame to rows that survived feature/label construction.
        common = ds.y_meta.index.intersection(X.index)
        if len(common) == 0:
            return {
                "status": "no_candidates",
                "reason": "Candidate labels did not overlap the supervised feature frame.",
                "horizon": horizon,
                "bullish_probability": None,
                "bearish_probability": None,
            }

        latest_idx = enriched_df.index[-1]
        latest_candidate = int(ds.candidates.get(latest_idx, 0)) if latest_idx in ds.candidates.index else 0

        sides: Dict[str, Dict[str, Any]] = {}
        fitted_meta_models: Dict[str, Dict[str, Any]] = {}
        for side, side_code in (("long", BULLISH), ("short", BEARISH)):
            sel = ds.y_meta.loc[common].notna() & (ds.candidates.loc[common] == side_code)
            n_cand = int(sel.sum())
            if n_cand < min_candidates:
                sides[side] = {
                    "status": "insufficient_candidates",
                    "n_candidates": n_cand,
                    "min_candidates": min_candidates,
                }
                continue

            X_side = X.loc[common[sel]]
            y_side = ds.y_meta.loc[common[sel]].astype(int)
            w_side = ds.weights.loc[common[sel]].to_numpy(dtype=float)
            evals = self.meta_suite.fit_and_evaluate(
                X_side,
                y_side,
                pd.Series(w_side, index=X_side.index),
                X_latest,
                side=side,
                purge_gap=max(1, int(purge_gap)),
                embargo_gap=int(embargo_gap),
                fast_mode=fast_mode,
            )
            if not evals:
                sides[side] = {"status": "insufficient_candidates", "n_candidates": n_cand}
                continue

            # Ensemble weighting by out-of-sample skill, exactly like the direction ensemble.
            raw_w: Dict[str, float] = {}
            for name, ev in evals.items():
                skill = max(0.01, ev.roc_auc - 0.45)
                brier_bonus = max(0.2, 1.0 - ev.brier_score * 2.0)
                raw_w[name] = skill * brier_bonus
            w_sum = sum(raw_w.values()) or 1.0
            norm = {k: v / w_sum for k, v in raw_w.items()}

            ref = evals.get("xgboost") or next(iter(evals.values()))
            prob = float(
                np.clip(sum(evals[k].latest_prob_calibrated * norm[k] for k in evals), 0.01, 0.99)
            )
            oof_ens = sum(evals[k].oof_probs * norm[k] for k in evals)
            cal = calibrate_oof_probabilities(
                oof_ens, y_side.to_numpy(dtype=int), ref.oof_mask, prob
            )
            if ref.oof_mask.sum() >= 25 and cal["is_calibrated"]:
                prob = float(np.clip(cal["latest_calibrated"], 0.01, 0.99))

            # A probability from a model with no out-of-sample skill must never veto a trade.
            min_auc = float(settings.META_LABEL_MIN_AUC)
            oos_auc = float(ref.roc_auc or 0.0)
            if oos_auc < min_auc:
                sides[side] = {
                    "status": "not_validated",
                    "n_candidates": n_cand,
                    "positive_rate": ref.positive_rate,
                    "probability": round(prob, 4),
                    "roc_auc": oos_auc,
                    "reason": (
                        f"Out-of-sample ROC AUC {oos_auc:.2f} < {min_auc:.2f}; "
                        "the meta-label probability is informational only."
                    ),
                }
                continue

            fitted_meta_models[side] = {
                "models": {k: ev.fitted_model for k, ev in evals.items()},
                "weights": norm,
                "roc_auc": float(ref.roc_auc or 0.0),
                "positive_rate": float(ref.positive_rate or 0.5),
                "n_candidates": n_cand,
            }
            sides[side] = {
                "status": "validated",
                "n_candidates": n_cand,
                "positive_rate": ref.positive_rate,
                "probability": round(prob, 4),
                "is_calibrated": bool(cal["is_calibrated"]),
                "calibration_method": str(cal["method"]),
                "brier_score": float(cal["brier_after"]),
                "brier_before_cal": float(cal["brier_before"]),
                "expected_calibration_error": float(cal["ece"]),
                "roc_auc": ref.roc_auc,
                "accuracy": ref.accuracy,
                "log_loss": ref.log_loss,
                "precision_at_k": ref.precision_at_k,
                "n_oof": ref.n_oof,
                "reliability_curve": list(cal["reliability_curve"]),
                "bucket_expectancy": ref.bucket_expectancy,
                "per_model": {
                    k: {
                        "roc_auc": ev.roc_auc,
                        "brier_score": ev.brier_score,
                        "weight": round(norm[k], 4),
                        "prob_calibrated": ev.latest_prob_calibrated,
                        "is_calibrated": ev.is_calibrated,
                    }
                    for k, ev in evals.items()
                },
            }

        long_prob = sides.get("long", {}).get("probability")
        short_prob = sides.get("short", {}).get("probability")
        validated_sides = [s for s in ("long", "short") if sides.get(s, {}).get("status") == "validated"]

        if not validated_sides:
            status = "insufficient_candidates"
            reason = (
                f"Meta-labeler needs >= {min_candidates} candidate bars per side "
                f"(long={sides.get('long', {}).get('n_candidates', 0)}, "
                f"short={sides.get('short', {}).get('n_candidates', 0)})."
            )
        elif latest_candidate == 0:
            status = "not_validated"
            reason = "Latest bar is not a strategy candidate; the meta-label probability does not apply."
        else:
            status = "validated"
            reason = "Meta-labeler validated on candidate bars."

        return {
            "status": status,
            "reason": reason,
            "horizon": horizon,
            "bullish_probability": round(long_prob, 4) if long_prob is not None else None,
            "bearish_probability": round(short_prob, 4) if short_prob is not None else None,
            "latest_bar_candidate": latest_candidate,
            "n_candidates": ds.n_candidates,
            "positive_rate": ds.positive_rate,
            "barrier": {
                "stop_mult": geometry.stop_mult,
                "target_pct": geometry.target_pct,
                "min_rr": geometry.min_rr,
                "holding_bars": geometry.holding_bars,
            },
            "sides": sides,
            "_fitted_meta_models": fitted_meta_models,
        }

    @staticmethod
    def _bundle_is_compatible(bundle: Optional[Dict[str, Any]]) -> bool:
        """Cheap check before building features: bundle must match the current schema."""
        return bool(
            isinstance(bundle, dict)
            and bundle.get("models")
            and bundle.get("feature_schema_version") == FEATURE_SCHEMA_VERSION
        )

    def _predict_from_bundle(
        self,
        symbol: str,
        horizon: str,
        bundle: Dict[str, Any],
        X_latest: pd.DataFrame,
        reg: Dict[str, Any],
        technical: Optional[Dict[str, Any]],
        smc: Optional[Dict[str, Any]],
        strategy_quality_score: float,
        fast_screener_mode: bool = False,
        model_scope: str = "symbol",
        bundle_meta: Optional[Dict[str, Any]] = None,
        candidate_series: Optional[pd.Series] = None,
    ) -> Optional[Dict[str, Any]]:
        models = bundle.get("models") or {}
        weights = bundle.get("weights") or {}
        cols = bundle.get("feature_columns") or FEATURE_COLUMNS
        bundle_schema = bundle.get("feature_schema_version")
        if bundle_schema is not None and bundle_schema != FEATURE_SCHEMA_VERSION:
            return None
        if not models or not all(c in X_latest.columns for c in cols):
            return None
        try:
            X_in = X_latest[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            per_probs: Dict[str, float] = {}
            for name, mod in models.items():
                raw_p = float(mod.predict_proba(X_in)[0, 1])
                if np.isfinite(raw_p):
                    per_probs[name] = float(np.clip(raw_p, 0.01, 0.99))
            if not per_probs:
                logger.warning("ml_bundle_non_finite_outputs", symbol=symbol, horizon=horizon)
                return None
            w_sum = sum(float(weights.get(k, 1.0)) for k in per_probs) or 1.0
            ens_prob = float(np.clip(sum(per_probs[k] * float(weights.get(k, 1.0)) for k in per_probs) / w_sum, 0.01, 0.99))

            regime_cals = bundle.get("regime_calibrators")
            global_cal = bundle.get("global_calibrator")
            cal_bucket: Optional[str] = None
            cal_method_used = str((bundle_meta or {}).get("metrics", {}).get("calibration_method", "platt"))
            if regime_cals or global_cal:
                ens_prob, cal_bucket, cal_method_used = apply_regime_calibrator(
                    ens_prob, reg.get("regime"), regime_cals, global_cal
                )

            t1_mod = bundle.get("t1_clf")
            if bundle.get("target_type") == "triple_barrier_t1":
                prob_t1_sl = ens_prob
            else:
                prob_t1_sl = (
                    float(np.clip(t1_mod.predict_proba(X_in)[0, 1], 0.01, 0.99))
                    if t1_mod is not None
                    else ens_prob
                )

            q_models = bundle.get("quantile_models") or {}
            if all(k in q_models for k in ("p10", "p50", "p90")):
                q10_r = float(q_models["p10"].predict(X_in)[0])
                q50_r = float(q_models["p50"].predict(X_in)[0])
                q90_r = float(q_models["p90"].predict(X_in)[0])
                p10_v, p50_v, p90_v = sorted((q10_r, q50_r, q90_r))
                p10_v, p50_v, p90_v = round(p10_v, 3), round(p50_v, 3), round(p90_v, 3)
                ret_dist = {
                    "mean_pct": p50_v,
                    "p10_pct": p10_v,
                    "p50_pct": p50_v,
                    "p90_pct": p90_v,
                    "std_pct": round(max(0.1, (p90_v - p10_v) / 2.563), 3),
                }
            else:
                ret_dist = dict(bundle.get("ret_dist_baseline") or {
                    "mean_pct": round((ens_prob - 0.5) * 6.0, 3),
                    "p10_pct": round((ens_prob - 0.5) * 6.0 - 3.5, 3),
                    "p50_pct": round((ens_prob - 0.5) * 6.0, 3),
                    "p90_pct": round((ens_prob - 0.5) * 6.0 + 3.5, 3),
                    "std_pct": 2.1,
                })
                p10_v = round(float(ret_dist.get("p10_pct", -3.5)), 3)
                p50_v = round(float(ret_dist.get("p50_pct", 0.0)), 3)
                p90_v = round(float(ret_dist.get("p90_pct", 3.5)), 3)
                p10_v, p50_v, p90_v = sorted((p10_v, p50_v, p90_v))
            uncertainty_width = round(float(p90_v - p10_v), 3)
            ver_meta = bundle_meta or {}
            active_ver = ver_meta.get("active_version") or ver_meta.get("version")
            saved_metrics = ver_meta.get("metrics") or bundle.get("metrics") or {}
            ens_acc = float(saved_metrics.get("validation_accuracy", 0.54))
            ens_auc = float(saved_metrics.get("validation_roc_auc", 0.55))
            ens_brier = float(saved_metrics.get("brier_score", 0.24))
            prod_ready = bool(ver_meta.get("production_ready", bundle.get("production_ready", ens_auc >= self.MIN_OOF_AUC_FOR_PRODUCTION)))

            probs_list = list(per_probs.values())
            majority = 1 if ens_prob >= 0.5 else -1
            agreement = sum(1 for p in probs_list if (1 if p >= 0.5 else -1) == majority) / max(1, len(probs_list))
            uncertainty = float(np.clip(np.std(probs_list) * 2.5 + (1.0 - abs(ens_prob - 0.5) * 2.0) * 0.4, 0.0, 1.0))
            reliability_score = float(np.clip((max(0.0, ens_auc - 0.45) * 220.0) * 0.55 + agreement * 25.0 + 18.0, 0.0, 100.0))

            xgb_mod = models.get("xgboost")
            shap_drivers = (
                (ver_meta.get("feature_importance") or {})
                if fast_screener_mode
                else (self._compute_shap(xgb_mod, X_in) if xgb_mod is not None else (ver_meta.get("feature_importance") or {}))
            )
            ai_indicators = compute_custom_ai_indicators(
                technical=technical or {"rsi_14": 50.0, "adx_14": 18.0, "relative_volume": 1.0},
                smc=smc or {},
                regime_info=reg,
                bullish_prob=ens_prob,
                prob_t1_before_sl=prob_t1_sl,
                expected_return_mean=float(ret_dist.get("mean_pct", 0.0)),
                prediction_reliability=reliability_score,
            )
            raw_score = (ens_prob - 0.5) * 200.0
            if not prod_ready:
                raw_score *= 0.40
            scope_label = "pooled" if model_scope == "pooled" else "symbol"
            source_label = "saved_pooled_bundle" if scope_label == "pooled" else "saved_bundle"

            # Evaluate saved candidate meta-labeler if bundled
            meta_models = bundle.get("meta_models") or {}
            meta_out: Optional[Dict[str, Any]] = None
            if meta_models:
                settings = get_settings()
                min_meta_auc = float(settings.META_LABEL_MIN_AUC)
                latest_cand = 0
                if candidate_series is not None and len(candidate_series) > 0:
                    try:
                        latest_cand = int(candidate_series.iloc[-1])
                    except Exception:
                        latest_cand = 0
                side_probs: Dict[str, Optional[float]] = {"long": None, "short": None}
                side_details: Dict[str, Dict[str, Any]] = {}
                for side in ("long", "short"):
                    m_info = meta_models.get(side)
                    if not m_info or not m_info.get("models"):
                        continue
                    m_mods = m_info["models"]
                    m_wts = m_info.get("weights") or {}
                    m_wsum = sum(float(m_wts.get(k, 1.0)) for k in m_mods) or 1.0
                    m_p = sum(
                        float(np.clip(m_mods[k].predict_proba(X_in)[0, 1], 0.01, 0.99)) * float(m_wts.get(k, 1.0))
                        for k in m_mods
                    ) / m_wsum
                    m_p = float(np.clip(m_p, 0.01, 0.99))
                    side_probs[side] = round(m_p, 4)
                    side_details[side] = {
                        "status": "validated" if float(m_info.get("roc_auc", 0.0)) >= min_meta_auc else "not_validated",
                        "roc_auc": float(m_info.get("roc_auc", 0.0)),
                        "positive_rate": float(m_info.get("positive_rate", 0.5)),
                        "n_candidates": int(m_info.get("n_candidates", 0)),
                        "probability": round(m_p, 4),
                    }
                active_side = "long" if latest_cand > 0 else ("short" if latest_cand < 0 else None)
                if active_side and side_details.get(active_side, {}).get("status") == "validated":
                    meta_status = "validated"
                    meta_reason = f"Saved {scope_label} meta-labeler validated on {active_side} candidate."
                    prob_t1_sl = float(side_probs[active_side] or prob_t1_sl)
                elif active_side is None:
                    meta_status = "not_validated"
                    meta_reason = "Latest bar is not a strategy candidate; meta-label probability is informational."
                else:
                    meta_status = "not_validated"
                    meta_reason = "Saved meta-labeler did not clear minimum OOS AUC for this side."
                meta_out = {
                    "status": meta_status,
                    "reason": meta_reason,
                    "horizon": horizon,
                    "bullish_probability": side_probs["long"],
                    "bearish_probability": side_probs["short"],
                    "latest_bar_candidate": latest_cand,
                    "model_scope": scope_label,
                    "sides": side_details,
                }

            ranker = bundle.get("ranker")
            expected_ret_rank: Optional[float] = None
            if ranker is not None:
                try:
                    expected_ret_rank = round(float(np.clip(ranker.predict(X_in)[0], 0.0, 1.0)), 4)
                except Exception:
                    expected_ret_rank = None

            out_dict: Dict[str, Any] = {
                "status": "validated" if prod_ready else "not_production_ready",
                "production_ready": prod_ready,
                "readiness_reason": f"Loaded promoted {scope_label} bundle {active_ver or 'active'} from ModelManager.",
                "model_type": f"Promoted{'Pooled' if scope_label == 'pooled' else ''}Ensemble({active_ver or 'active'})",
                "model_version": str(active_ver or "active"),
                "model_scope": scope_label,
                "inference_source": source_label,
                "samples": int(saved_metrics.get("samples", 200)),
                "bullish_probability": round(ens_prob, 4),
                "bearish_probability": round(1.0 - ens_prob, 4),
                "positive_rate": bundle.get("positive_rate", saved_metrics.get("positive_rate")) or 0.5,
                "prob_target1_before_sl": round(prob_t1_sl, 4),
                "expected_return_p10": p10_v,
                "expected_return_p50": p50_v,
                "expected_return_p90": p90_v,
                "uncertainty_width": uncertainty_width,
                "expected_return_rank": expected_ret_rank,
                "validation_ic": saved_metrics.get("oof_ic"),
                "validation_rank_ic": saved_metrics.get("oof_rank_ic"),
                "decile_spread_pct": saved_metrics.get("oof_decile_spread_pct"),
                "expected_return_distribution": ret_dist,
                "expected_volatility_ann_pct": reg.get("garch_forecast", {}).get(
                    "garch_1d_ann_vol_pct", reg.get("volatility_annualized_pct", 0.0)
                ),
                "prediction_uncertainty": round(uncertainty, 4),
                "model_agreement": round(agreement, 4),
                "market_regime": reg["regime"],
                "strategy_quality": round(strategy_quality_score, 2),
                "prediction_reliability": round(reliability_score, 2),
                "validation_accuracy": round(ens_acc, 4),
                "validation_roc_auc": round(ens_auc, 4),
                "brier_score": round(ens_brier, 4),
                "calibration_method": cal_method_used,
                "calibration_regime_bucket": cal_bucket,
                "expected_calibration_error": float(saved_metrics.get("expected_calibration_error", 0.0)),
                "ml_score": round(float(np.clip(raw_score, -100.0, 100.0)), 2),
                "per_model_metrics": {
                    k: {"accuracy": ens_acc, "roc_auc": ens_auc, "brier_score": ens_brier, "weight": round(float(weights.get(k, 1.0)) / w_sum, 4), "prob_calibrated": round(per_probs[k], 4)}
                    for k in per_probs
                },
                "sequence_model": {"status": "promoted_tabular_bundle_active", "architecture": "ensemble", "bullish_probability": None, "validation_roc_auc": None},
                "ai_indicators": ai_indicators,
                "shap_drivers": shap_drivers,
            }
            if meta_out is not None:
                out_dict["meta_label"] = meta_out
            return out_dict
        except Exception as exc:
            logger.warning(
                "ml_bundle_inference_failed",
                symbol=symbol,
                horizon=horizon,
                error=f"{type(exc).__name__}: {exc}",
            )
            return None

    def predict_next(
        self,
        enriched_df: pd.DataFrame,
        horizon: str = "short_term",
        technical: Optional[Dict[str, Any]] = None,
        smc: Optional[Dict[str, Any]] = None,
        regime_info: Optional[Dict[str, Any]] = None,
        context_meta: Optional[Dict[str, float]] = None,
        strategy_quality_score: float = 50.0,
        sequence_arch: str = "lstm",
        symbol: Optional[str] = None,
        use_saved_model: bool = True,
        fast_screener_mode: bool = False,
        candidate_series: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        """Return a prediction, reusing the one for identical input bars when it is cached.

        The cache key holds the symbol, horizon, fast mode, the active bundle version and the
        last bar's timestamp, length and close. A fresh bar, a new symbol or a re-promoted
        bundle therefore always infers again, without waiting for the cache to expire.
        """
        cache_key: Optional[tuple] = None
        try:
            if symbol and len(enriched_df) > 0 and "close" in enriched_df.columns:
                active_version = None
                if use_saved_model:
                    get_version = getattr(self.model_manager, "get_active_version", None)
                    if get_version is not None:
                        if horizon in ("short_term", "swing"):
                            active_version = get_version(POOLED_SYMBOL, horizon) or get_version(
                                symbol.upper(), horizon
                            )
                        else:
                            active_version = get_version(symbol.upper(), horizon) or get_version(
                                POOLED_SYMBOL, horizon
                            )
                cache_key = (
                    symbol.upper(),
                    horizon,
                    bool(fast_screener_mode),
                    bool(use_saved_model),
                    active_version,
                    str(enriched_df.index[-1]),
                    int(len(enriched_df)),
                    round(float(enriched_df["close"].iloc[-1]), 4),
                )
                with self._predict_cache_lock:
                    hit = self._predict_cache.get(cache_key)
                if hit is not None and (time.monotonic() - hit[0]) < self.PREDICTION_CACHE_TTL_SECONDS:
                    return copy.deepcopy(hit[1])
        except Exception:
            cache_key = None

        out = self._predict_next_uncached(
            enriched_df=enriched_df,
            horizon=horizon,
            technical=technical,
            smc=smc,
            regime_info=regime_info,
            context_meta=context_meta,
            strategy_quality_score=strategy_quality_score,
            sequence_arch=sequence_arch,
            symbol=symbol,
            use_saved_model=use_saved_model,
            fast_screener_mode=fast_screener_mode,
            candidate_series=candidate_series,
        )
        if cache_key is not None:
            with self._predict_cache_lock:
                if len(self._predict_cache) >= self.PREDICTION_CACHE_MAX_ENTRIES:
                    self._predict_cache.pop(next(iter(self._predict_cache)), None)
                self._predict_cache[cache_key] = (time.monotonic(), copy.deepcopy(out))
        return out

    def _predict_next_uncached(
        self,
        enriched_df: pd.DataFrame,
        horizon: str = "short_term",
        technical: Optional[Dict[str, Any]] = None,
        smc: Optional[Dict[str, Any]] = None,
        regime_info: Optional[Dict[str, Any]] = None,
        context_meta: Optional[Dict[str, float]] = None,
        strategy_quality_score: float = 50.0,
        sequence_arch: str = "lstm",
        symbol: Optional[str] = None,
        use_saved_model: bool = True,
        fast_screener_mode: bool = False,
        candidate_series: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        """Train chronologically (or infer via promoted ModelManager bundle), calibrate OOF probabilities & explain.

        When ``candidate_series`` is supplied (per-bar candidate direction produced by the
        rule-based strategy layer), a **meta-labeler** is trained on those candidate bars
        only and reports ``P(target hit before stop | candidate)`` per side.
        """
        reg = regime_info or self.regime_detector.detect(enriched_df)
        # The live regime label is deliberately NOT written into the feature row: the live
        # detector flips on knife-edge thresholds, which made one bar give different
        # probabilities on the scan and on the detail page. The causal regime series in the
        # bars is used instead, exactly as in training. Only ``context_meta`` overrides it.
        meta = dict(context_meta or {})

        # 0. Use promoted saved model artifact for low-latency inference.
        #    For 1d horizons (short_term / swing), prefer the cross-sectional pooled model first;
        #    for intraday horizons, prefer per-symbol first with pooled fallback.
        if symbol and use_saved_model:
            if horizon in ("short_term", "swing"):
                candidates = (
                    (POOLED_SYMBOL, "pooled"),
                    (symbol, "symbol"),
                )
            else:
                candidates = (
                    (symbol, "symbol"),
                    (POOLED_SYMBOL, "pooled"),
                )
            bundle: Optional[Dict[str, Any]] = None
            bundle_meta: Optional[Dict[str, Any]] = None
            model_scope = "unavailable"
            for candidate_symbol, candidate_scope in candidates:
                cand_bundle, cand_meta = self.model_manager.load_active_bundle_with_meta(
                    candidate_symbol, horizon
                )
                if self._bundle_is_compatible(cand_bundle):
                    bundle, bundle_meta, model_scope = cand_bundle, cand_meta, candidate_scope
                    break
            if bundle:
                feat_df = self.feature_engineer.build_features(enriched_df, context_meta=meta)
                if not feat_df.empty:
                    bundle_cols = [c for c in (bundle.get("feature_columns") or FEATURE_COLUMNS) if c in feat_df.columns]
                    X_lat_fast = (
                        feat_df[bundle_cols]
                        .iloc[[-1]]
                        .replace([np.inf, -np.inf], np.nan)
                        .ffill()
                        .fillna(0.0)
                    )
                    saved_out = self._predict_from_bundle(
                        symbol=symbol,
                        horizon=horizon,
                        bundle=bundle,
                        X_latest=X_lat_fast,
                        reg=reg,
                        technical=technical,
                        smc=smc,
                        strategy_quality_score=strategy_quality_score,
                        fast_screener_mode=fast_screener_mode,
                        model_scope=model_scope,
                        bundle_meta=bundle_meta,
                        candidate_series=candidate_series,
                    )
                    if saved_out is not None:
                        if "meta_label" not in saved_out:
                            saved_out["meta_label"] = {
                                "status": "unavailable_saved_bundle",
                                "reason": (
                                    "A promoted model bundle was used for inference, so no meta-labeler "
                                    "could be trained on this evaluation's candidate bars."
                                ),
                                "horizon": horizon,
                                "bullish_probability": None,
                                "bearish_probability": None,
                            }
                        saved_out["latest_feature_snapshot"] = {
                            col: round(float(X_lat_fast[col].iloc[0]), 6)
                            for col in bundle_cols
                            if col in X_lat_fast.columns
                        }
                        return saved_out

        if fast_screener_mode:
            return {
                "status": "inference_unavailable",
                "production_ready": False,
                "readiness_reason": "No promoted saved model bundle (symbol or pooled); screener inference never trains models.",
                "model_type": "SavedBundleInference",
                "model_version": "unavailable",
                "model_scope": "unavailable",
                "inference_source": "unavailable",
                "samples": 0,
                "bullish_probability": None,
                "bearish_probability": None,
                "positive_rate": None,
                "prob_target1_before_sl": None,
                "meta_label": {"status": "unavailable_saved_bundle", "reason": "No saved inference bundle."},
                "expected_return_distribution": None,
                "prediction_uncertainty": 1.0,
                "model_agreement": 0.0,
                "prediction_reliability": 0.0,
                "validation_accuracy": None,
                "validation_roc_auc": None,
                "brier_score": None,
                "ml_score": 0.0,
                "per_model_metrics": {},
                "shap_drivers": {},
            }

        fwd_bars = self.feature_engineer.horizon_forward_bars(horizon)
        X, y_dir, y_t1_sl, y_fwd_ret, X_latest = self.feature_engineer.prepare_supervised_dataset(
            enriched_df, horizon=horizon, context_meta=meta
        )

        # Meta-labeler: trained ONLY on strategy-candidate bars, labelled with the real risk
        # plan's triple barrier and weighted by sample uniqueness.
        meta_label_info = self._fit_meta_labeler(
            enriched_df=enriched_df,
            X=X,
            X_latest=X_latest,
            candidate_series=candidate_series,
            horizon=horizon,
            purge_gap=fwd_bars,
            embargo_gap=max(fwd_bars, int(get_settings().ML_EMBARGO_BARS)),
            fast_mode=fast_screener_mode,
        )
        fitted_meta_models = meta_label_info.pop("_fitted_meta_models", {})

        if len(X) < 60 or y_dir.nunique() < 2:
            return {
                "status": "insufficient_data",
                "production_ready": False,
                "readiness_reason": f"Insufficient training samples ({len(X)} < 60 minimum, 120 production minimum).",
                "model_type": "RegimeWeightedEnsemble",
                "samples": int(len(X)),
                "positive_rate": round(float(y_dir.mean()), 4),
                "bullish_probability": None,
                "bearish_probability": None,
                "prob_target1_before_sl": None,
                "meta_label": meta_label_info,
                "expected_return_distribution": None,
                "expected_volatility_ann_pct": reg.get("volatility_annualized_pct", 0.0),
                "prediction_uncertainty": 1.0,
                "model_agreement": 0.0,
                "market_regime": reg["regime"],
                "strategy_quality": round(strategy_quality_score, 2),
                "prediction_reliability": 0.0,
                "validation_accuracy": None,
                "validation_roc_auc": None,
                "brier_score": None,
                "ml_score": 0.0,
                "per_model_metrics": {},
                "sequence_model": {"status": "gated_insufficient_data"},
                "ai_indicators": {},
                "shap_drivers": {},
            }

        # 1. Fit & chronologically validate tabular models with true horizon purge_gap & embargo >= fwd_bars
        settings = get_settings()
        eff_embargo = max(fwd_bars, int(settings.ML_EMBARGO_BARS))
        evals = self.tabular_suite.fit_and_evaluate(
            X, y_dir, X_latest, purge_gap=fwd_bars, embargo_gap=eff_embargo, fast_mode=fast_screener_mode
        )
        priors = reg.get("priors", {"tree": 1.0, "linear": 1.0, "sequence": 1.0})

        # 2. Validation-based & regime-weighted ensemble
        raw_weights: Dict[str, float] = {}
        for name, ev in evals.items():
            skill = max(0.01, ev.roc_auc - 0.45)
            brier_bonus = max(0.2, 1.0 - ev.brier_score * 2.0)
            fam_prior = priors.get(ev.family, 1.0)
            raw_weights[name] = skill * brier_bonus * fam_prior

        w_sum = sum(raw_weights.values()) or 1.0
        norm_weights = {k: v / w_sum for k, v in raw_weights.items()}

        # Optional gated deep learning sequence model using TRUE latest window (including recent unlabeled tail)
        best_tab_auc = max(ev.roc_auc for ev in evals.values())
        if fast_screener_mode:
            seq_res = {"status": "skipped_fast_screener", "architecture": sequence_arch, "bullish_probability": None, "validation_roc_auc": None}
        else:
            latest_win = self.feature_engineer.build_latest_sequence(enriched_df, seq_len=20, context_meta=meta)
            seq_res = self.sequence_runner.evaluate_if_ready(
                X=X.to_numpy(dtype=np.float32),
                y=y_dir.to_numpy(dtype=np.float32),
                architecture=sequence_arch,
                tabular_auc=best_tab_auc,
                purge_gap=fwd_bars,
                embargo_gap=eff_embargo,
                latest_window=latest_win,
            )

        ensemble_bull_prob = sum(evals[k].latest_prob_calibrated * norm_weights[k] for k in evals)
        if seq_res.get("status") == "validated" and seq_res.get("bullish_probability") is not None:
            seq_w = 0.15 * priors.get("sequence", 1.0)
            ensemble_bull_prob = (1.0 - seq_w) * ensemble_bull_prob + seq_w * float(seq_res["bullish_probability"])

        ensemble_bull_prob = float(np.clip(ensemble_bull_prob, 0.01, 0.99))
        ensemble_bear_prob = round(1.0 - ensemble_bull_prob, 4)

        # Ensemble out-of-sample metrics + Platt-vs-Isotonic reliability curve + per-regime OOF breakdown
        ref_key = "xgboost" if "xgboost" in evals else next(iter(evals))
        valid_mask = evals[ref_key].oof_mask
        y_arr = y_dir.to_numpy(dtype=int)
        oof_ens_raw = sum(evals[k].oof_probs * norm_weights[k] for k in evals)
        ens_cal = calibrate_oof_probabilities(oof_ens_raw, y_arr, valid_mask, ensemble_bull_prob)
        if valid_mask.sum() >= 25 and ens_cal["is_calibrated"]:
            ensemble_bull_prob = float(np.clip(ens_cal["latest_calibrated"], 0.01, 0.99))
            ensemble_bear_prob = round(1.0 - ensemble_bull_prob, 4)
        oof_ens = ens_cal["oof_calibrated"]
        if valid_mask.sum() >= 15 and len(np.unique(y_arr[valid_mask])) == 2:
            from sklearn.metrics import accuracy_score, roc_auc_score

            ens_acc = round(float(accuracy_score(y_arr[valid_mask], (oof_ens[valid_mask] >= 0.5).astype(int))), 4)
            ens_auc = round(float(roc_auc_score(y_arr[valid_mask], oof_ens[valid_mask])), 4)
            ens_brier = float(ens_cal["brier_after"])
        else:
            ens_acc, ens_auc, ens_brier = 0.5, 0.5, 0.25

        # Per-regime OOF performance metrics on held-out folds
        inv_regime = {float(v): k for k, v in REGIME_CODE_MAP.items()}
        regime_oof_metrics: Dict[str, Dict[str, Any]] = {}
        if valid_mask.sum() >= 10 and "regime_code" in X.columns:
            from sklearn.metrics import accuracy_score as _acc_sc, brier_score_loss as _brier_sc, roc_auc_score as _auc_sc

            reg_codes = X["regime_code"].to_numpy(dtype=float)
            for r_code in np.unique(reg_codes[valid_mask]):
                r_mask = valid_mask & (reg_codes == r_code)
                cnt = int(np.sum(r_mask))
                if cnt < 5:
                    continue
                r_name = inv_regime.get(float(r_code), "SIDEWAYS_MARKET")
                r_y = y_arr[r_mask]
                r_p = oof_ens[r_mask]
                r_acc = round(float(_acc_sc(r_y, (r_p >= 0.5).astype(int))), 4)
                r_brier = round(float(_brier_sc(r_y, r_p)), 4)
                r_auc = round(float(_auc_sc(r_y, r_p)), 4) if len(np.unique(r_y)) == 2 else None
                regime_oof_metrics[r_name] = {
                    "samples": cnt,
                    "accuracy": r_acc,
                    "roc_auc": r_auc,
                    "brier_score": r_brier,
                }

        # 3. Probability of reaching Target 1 before Stop Loss (purged+embargoed OOF-calibrated XGBoost)
        prob_t1_sl = ensemble_bull_prob
        t1_clf = None
        if y_t1_sl.nunique() >= 2 and len(X) >= 60:
            t1_oof = np.full(len(X), 0.5, dtype=float)
            t1_mask = np.zeros(len(X), dtype=bool)
            if not fast_screener_mode:
                for tr_i, val_i in purged_embargoed_splits(len(X), n_splits=3, purge_gap=fwd_bars, embargo_gap=eff_embargo):
                    if len(tr_i) >= 20 and y_t1_sl.iloc[tr_i].nunique() >= 2:
                        f_clf = XGBClassifier(n_estimators=70, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=1)
                        f_clf.fit(X.iloc[tr_i], y_t1_sl.iloc[tr_i])
                        t1_oof[val_i] = f_clf.predict_proba(X.iloc[val_i])[:, 1]
                        t1_mask[val_i] = True
            t1_clf = XGBClassifier(
                n_estimators=40 if fast_screener_mode else 70,
                learning_rate=0.05,
                max_depth=3,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )
            t1_clf.fit(X, y_t1_sl)
            raw_t1 = float(t1_clf.predict_proba(X_latest)[0, 1])
            t1_cal = calibrate_oof_probabilities(t1_oof, y_t1_sl.to_numpy(dtype=int), t1_mask, raw_t1)
            prob_t1_sl = float(t1_cal["latest_calibrated"])

        # 4. Expected return distribution
        ret_dist = (
            {
                "mean_pct": round(float(y_fwd_ret.mean()), 3),
                "p10_pct": round(float(np.percentile(y_fwd_ret, 10)), 3),
                "p50_pct": round(float(np.percentile(y_fwd_ret, 50)), 3),
                "p90_pct": round(float(np.percentile(y_fwd_ret, 90)), 3),
                "std_pct": round(float(y_fwd_ret.std(ddof=1)), 3),
            }
            if fast_screener_mode
            else self._predict_return_distribution(X, y_fwd_ret, X_latest)
        )

        # 5. Model agreement, uncertainty & reliability
        model_probs = [ev.latest_prob_calibrated for ev in evals.values()]
        prob_std = float(np.std(model_probs))
        signs = [1 if p >= 0.5 else -1 for p in model_probs]
        majority_sign = 1 if ensemble_bull_prob >= 0.5 else -1
        agreement = sum(1 for s in signs if s == majority_sign) / len(signs)
        uncertainty = float(np.clip(prob_std * 2.5 + (1.0 - abs(ensemble_bull_prob - 0.5) * 2.0) * 0.4, 0.0, 1.0))

        # Production readiness honesty check
        prod_ready = True
        reasons = []
        if len(X) < self.MIN_SAMPLES_FOR_PRODUCTION:
            prod_ready = False
            reasons.append(f"Samples {len(X)} < {self.MIN_SAMPLES_FOR_PRODUCTION} required for production reliability")
        if ens_auc < self.MIN_OOF_AUC_FOR_PRODUCTION:
            prod_ready = False
            reasons.append(f"OOF ROC-AUC {ens_auc:.3f} < {self.MIN_OOF_AUC_FOR_PRODUCTION}")
        if ens_brier > 0.26:
            prod_ready = False
            reasons.append(f"Calibration Brier score {ens_brier:.3f} > 0.26")
        readiness_reason = "Validated for production inference." if prod_ready else "; ".join(reasons)

        reliability_score = float(
            np.clip(
                (max(0.0, ens_auc - 0.45) * 220.0) * 0.55
                + agreement * 25.0
                + (min(1.0, len(X) / 250.0) * 20.0),
                0.0,
                100.0,
            )
        )

        # 6. Cross-Fold SHAP Stability Pruning & Attribution
        if fast_screener_mode:
            imps = getattr(evals[ref_key].fitted_model, "feature_importances_", np.zeros(len(FEATURE_COLUMNS)))
            ranked_imps = sorted(zip(FEATURE_COLUMNS, imps), key=lambda x: abs(float(x[1])), reverse=True)[:8]
            shap_drivers = {k: round(float(v), 4) for k, v in ranked_imps}
            shap_stability = {"status": "skipped_fast_screener", "pruned_features": [], "stable_features_count": len(FEATURE_COLUMNS)}
        else:
            shap_stability = self._audit_shap_stability(evals[ref_key].fold_models, X)
            raw_shap = self._compute_shap(evals[ref_key].fitted_model, X_latest)
            pruned_set = set(shap_stability.get("pruned_features", []))
            shap_drivers = {k: v for k, v in raw_shap.items() if k not in pruned_set} or raw_shap

        # 7. 13 Custom AI Indicators
        ai_indicators = compute_custom_ai_indicators(
            technical=technical or {"rsi_14": 50.0, "adx_14": 18.0, "relative_volume": 1.0},
            smc=smc or {},
            regime_info=reg,
            bullish_prob=ensemble_bull_prob,
            prob_t1_before_sl=prob_t1_sl,
            expected_return_mean=ret_dist["mean_pct"],
            prediction_reliability=reliability_score,
        )

        raw_score = (ensemble_bull_prob - 0.5) * 200.0
        if not prod_ready:
            raw_score *= 0.40

        per_model_metrics = {
            name: {
                "accuracy": ev.accuracy,
                "roc_auc": ev.roc_auc,
                "brier_score": ev.brier_score,
                "weight": round(norm_weights[name], 4),
                "prob_calibrated": ev.latest_prob_calibrated,
                "is_calibrated": ev.is_calibrated,
            }
            for name, ev in evals.items()
        }

        return {
            "status": "validated" if prod_ready else "not_production_ready",
            "production_ready": prod_ready,
            "readiness_reason": readiness_reason,
            "model_type": "Ensemble(XGB+LGBM+LogReg Fast)" if fast_screener_mode else "Ensemble(XGB+LGBM+CatBoost+RF+LogReg)",
            "inference_source": "online_purged_cv",
            "samples": int(len(X)),
            "positive_rate": round(float(y_dir.mean()), 4),
            "bullish_probability": round(ensemble_bull_prob, 4),
            "bearish_probability": ensemble_bear_prob,
            "prob_target1_before_sl": round(prob_t1_sl, 4),
            "meta_label": meta_label_info,
            "expected_return_distribution": ret_dist,
            "expected_volatility_ann_pct": reg.get("garch_forecast", {}).get(
                "garch_1d_ann_vol_pct", reg.get("volatility_annualized_pct", 0.0)
            ),
            "prediction_uncertainty": round(uncertainty, 4),
            "model_agreement": round(agreement, 4),
            "market_regime": reg["regime"],
            "strategy_quality": round(strategy_quality_score, 2),
            "prediction_reliability": round(reliability_score, 2),
            "validation_accuracy": ens_acc,
            "validation_roc_auc": ens_auc,
            "brier_score": ens_brier,
            "brier_score_uncalibrated": float(ens_cal["brier_before"]),
            "calibration_method": str(ens_cal["method"]),
            "expected_calibration_error": float(ens_cal["ece"]),
            "reliability_curve": list(ens_cal["reliability_curve"]),
            "regime_oof_metrics": regime_oof_metrics,
            "shap_stability": shap_stability,
            "ml_score": round(float(np.clip(raw_score, -100.0, 100.0)), 2),
            "per_model_metrics": per_model_metrics,
            "sequence_model": seq_res,
            "ai_indicators": ai_indicators,
            "shap_drivers": shap_drivers,
            "fitted_bundle": {
                "models": {k: ev.fitted_model for k, ev in evals.items()},
                "weights": norm_weights,
                "feature_columns": FEATURE_COLUMNS,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "t1_clf": t1_clf,
                "meta_models": fitted_meta_models,
                "ret_dist_baseline": ret_dist,
                "metrics": {
                    "validation_accuracy": ens_acc,
                    "validation_roc_auc": ens_auc,
                    "brier_score": ens_brier,
                    "calibration_method": str(ens_cal["method"]),
                    "expected_calibration_error": float(ens_cal["ece"]),
                    "samples": int(len(X)),
                    "positive_rate": round(float(y_dir.mean()), 4),
                },
                "production_ready": prod_ready,
            },
            "feature_matrix": X,
        }

    @staticmethod
    def _predict_return_distribution(
        X: pd.DataFrame, y_fwd_ret: pd.Series, X_latest: pd.DataFrame
    ) -> Dict[str, float]:
        """Predict forward return quantiles (p10, p50, p90) and empirical spread."""
        try:
            q10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=50, max_depth=3, random_state=42).fit(X, y_fwd_ret)
            q50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=50, max_depth=3, random_state=42).fit(X, y_fwd_ret)
            q90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=50, max_depth=3, random_state=42).fit(X, y_fwd_ret)
            p10 = float(q10.predict(X_latest)[0])
            p50 = float(q50.predict(X_latest)[0])
            p90 = float(q90.predict(X_latest)[0])
            p10_s, p90_s = min(p10, p50), max(p90, p50)
            return {
                "mean_pct": round(float((p10_s + 2 * p50 + p90_s) / 4.0), 3),
                "p10_pct": round(p10_s, 3),
                "p50_pct": round(p50, 3),
                "p90_pct": round(p90_s, 3),
                "std_pct": round(max(0.01, (p90_s - p10_s) / 2.56), 3),
            }
        except Exception:
            return {
                "mean_pct": round(float(y_fwd_ret.mean()), 3),
                "p10_pct": round(float(np.percentile(y_fwd_ret, 10)), 3),
                "p50_pct": round(float(np.percentile(y_fwd_ret, 50)), 3),
                "p90_pct": round(float(np.percentile(y_fwd_ret, 90)), 3),
                "std_pct": round(float(y_fwd_ret.std(ddof=1)), 3),
            }

    @staticmethod
    def _audit_shap_stability(
        fold_models: list,
        X: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Compute cross-fold SHAP stability & prune zero/sign-flipping features across CV splits."""
        settings = get_settings()
        min_folds = int(settings.ML_SHAP_STABILITY_MIN_FOLDS)
        min_cons = float(settings.ML_SHAP_MIN_SIGN_CONSISTENCY)
        if not fold_models or len(fold_models) < min_folds:
            return {"status": "insufficient_folds", "pruned_features": [], "stable_features_count": len(FEATURE_COLUMNS)}

        fold_means: List[np.ndarray] = []
        for f_model, val_idx in fold_models:
            try:
                sample_x = X.iloc[val_idx[: min(24, len(val_idx))]]
                exp = shap.TreeExplainer(f_model)
                svals = exp.shap_values(sample_x)
                if isinstance(svals, list):
                    arr = np.asarray(svals[-1], dtype=float)
                elif np.ndim(svals) == 3:
                    arr = np.asarray(svals, dtype=float)[:, :, -1]
                else:
                    arr = np.asarray(svals, dtype=float)
                fold_means.append(np.mean(arr, axis=0))
            except Exception:
                continue

        if len(fold_means) < min_folds:
            return {"status": "skipped", "pruned_features": [], "stable_features_count": len(FEATURE_COLUMNS)}

        mat = np.vstack(fold_means)  # (n_folds, n_features)
        pruned: List[str] = []
        stable: List[str] = []
        for idx, col in enumerate(FEATURE_COLUMNS):
            col_vals = mat[:, idx]
            mean_abs = float(np.mean(np.abs(col_vals)))
            pos_frac = float(np.mean(col_vals > 0))
            neg_frac = float(np.mean(col_vals < 0))
            consistency = max(pos_frac, neg_frac)
            if mean_abs < 1e-4 or consistency < min_cons:
                pruned.append(col)
            else:
                stable.append(col)
        return {
            "status": "evaluated",
            "folds_evaluated": len(fold_means),
            "stable_features_count": len(stable),
            "pruned_features_count": len(pruned),
            "pruned_features": pruned,
        }

    @staticmethod
    def _compute_shap(model: Any, X_latest: pd.DataFrame) -> Dict[str, float]:
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_latest)
            if isinstance(shap_vals, list):
                vals = np.asarray(shap_vals[-1])[0]
            elif np.ndim(shap_vals) == 3:
                vals = np.asarray(shap_vals)[0, :, -1]
            else:
                vals = np.asarray(shap_vals)[0]
            cols = list(X_latest.columns)
            ranked = sorted(
                zip(cols, vals),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:8]
            return {k: round(float(v), 4) for k, v in ranked}
        except Exception:
            cols = list(X_latest.columns)
            importances = getattr(model, "feature_importances_", np.zeros(len(cols)))
            ranked = sorted(
                zip(cols, importances),
                key=lambda item: float(item[1]),
                reverse=True,
            )[:8]
            return {k: round(float(v), 4) for k, v in ranked}
