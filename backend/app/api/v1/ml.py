"""ML Pipeline Management, Training, Versioning, Drift & Rollback Endpoints."""

import asyncio
from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.concurrency import heavy_job_slot
from app.core.security import require_auth, validate_symbol_input
from app.db.session import try_get_db_session
from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.model_manager import ModelManager
from app.engines.ml.models_sequence import SequenceModelRunner
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.models.model_registry import MLModelRecord
from app.schemas.signal import HorizonType

router = APIRouter(prefix="/ml", tags=["Machine Learning"])
_data_engine = get_shared_data_engine()
_tech_engine = TechnicalAnalysisEngine()
_smc_engine = SmartMoneyConceptsEngine()
_regime_detector = QuantitativeRegimeDetector()
_model_manager = ModelManager()
_ml_engine = MLPredictionEngine(model_manager=_model_manager)


@router.get("/architectures")
async def list_ml_architectures() -> dict:
    """List tabular and gated PyTorch sequence model architectures."""
    return {
        "tabular_models": ["xgboost", "lightgbm", "catboost", "random_forest", "logistic_regression"],
        "sequence_architectures": SequenceModelRunner.available_architectures(),
        "sequence_min_samples_gate": SequenceModelRunner.MIN_SAMPLES_FOR_DEEP_LEARNING,
        "production_min_samples": MLPredictionEngine.MIN_SAMPLES_FOR_PRODUCTION,
        "production_min_oof_roc_auc": MLPredictionEngine.MIN_OOF_AUC_FOR_PRODUCTION,
    }


@router.post("/train/{symbol}")
async def train_and_register_model(
    symbol: str,
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    exchange: str = Query("NSE", pattern="^(NSE|BSE)$"),
    sequence_arch: str = Query("lstm", pattern="^(lstm|gru|tcn|cnn_lstm|transformer|tft)$"),
    principal: str = Depends(require_auth),
) -> dict:
    """Train ensemble chronologically on historical bars, evaluate OOF metrics & persist to MLflow + DB."""
    clean_sym = validate_symbol_input(symbol)

    def _train_sync():
        rep = _data_engine.fetch_ohlcv(symbol=clean_sym, timeframe="1d", exchange=exchange, period="2y", min_bars=60)
        if not rep.passed:
            raise ValueError(f"Insufficient historical data for {clean_sym}: {rep.warnings}")

        nifty_rep = _data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="2y", min_bars=40)
        nifty_df = nifty_rep.cleaned_df if nifty_rep.passed else None
        enriched = _tech_engine.compute_dataframe(rep.cleaned_df, benchmark_df=nifty_df)
        technical = _tech_engine.summarize(enriched)
        smc = _smc_engine.analyze(enriched)
        regime_info = _regime_detector.detect(enriched)

        pred = _ml_engine.predict_next(
            enriched_df=enriched,
            horizon=horizon.value,
            technical=technical,
            smc=smc,
            regime_info=regime_info,
            sequence_arch=sequence_arch,
            use_saved_model=False,
        )

        fitted_bundle = pred.pop("fitted_bundle", None)
        feat_matrix = pred.pop("feature_matrix", None)

        version_meta = None
        if fitted_bundle is not None and feat_matrix is not None:
            metrics = {
                "validation_accuracy": float(pred.get("validation_accuracy") or 0.0),
                "validation_roc_auc": float(pred.get("validation_roc_auc") or 0.0),
                "brier_score": float(pred.get("brier_score") or 0.25),
                "samples": float(pred.get("samples") or 0),
            }
            version_meta = _model_manager.save_and_track(
                symbol=clean_sym,
                horizon=horizon.value,
                model_bundle=fitted_bundle,
                metrics=metrics,
                feature_importance=pred.get("shap_drivers", {}),
                baseline_features=feat_matrix,
                params={"horizon": horizon.value, "regime": regime_info["regime"], "sequence_arch": sequence_arch},
                production_ready=bool(pred.get("production_ready")),
            )
        return pred, version_meta, regime_info

    try:
        async with heavy_job_slot(principal, "ml_train"):
            pred, version_meta, regime_info = await asyncio.to_thread(_train_sync)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if version_meta is not None:
        db = await try_get_db_session()
        if db is not None:
            try:
                db.add(
                    MLModelRecord(
                        model_name=str(pred.get("model_type", "RegimeWeightedEnsemble"))[:64],
                        algorithm=sequence_arch,
                        symbol=clean_sym,
                        horizon=horizon.value,
                        version=str(version_meta.get("version", "v1")),
                        train_samples=int(pred.get("samples") or 0),
                        validation_accuracy=float(pred.get("validation_accuracy") or 0.0),
                        validation_roc_auc=float(pred.get("validation_roc_auc") or 0.0),
                        brier_score=float(pred.get("brier_score") or 0.25),
                        drift_psi=0.0,
                        is_active=bool(pred.get("production_ready")),
                        feature_importance=pred.get("shap_drivers", {}),
                        hyperparameters={"horizon": horizon.value, "regime": regime_info["regime"], "sequence_arch": sequence_arch},
                    )
                )
                await db.commit()
            except Exception:
                await db.rollback()
            finally:
                await db.close()

    if pred.get("production_ready") is not True:
        pred = {
            **pred,
            "bullish_probability": None,
            "bearish_probability": None,
            "prob_target1_before_sl": None,
            "positive_rate": None,
        }

    return {
        "prediction": pred,
        "registry": version_meta,
    }


@router.get("/models/{symbol}")
async def list_model_versions(
    symbol: str,
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
) -> dict:
    """List versioned ML models and active deployment pointer for a symbol."""
    clean_sym = validate_symbol_input(symbol)
    return _model_manager.list_versions(symbol=clean_sym, horizon=horizon.value)


@router.post("/rollback/{symbol}")
async def rollback_model_version(
    symbol: str,
    target_version: str = Query(..., pattern="^v\\d+$"),
    horizon: HorizonType = Query(HorizonType.SHORT_TERM),
    _: str = Depends(require_auth),
) -> dict:
    """Roll back active ML model pointer to a previously validated version."""
    clean_sym = validate_symbol_input(symbol)
    try:
        return _model_manager.rollback_to_version(
            symbol=clean_sym,
            horizon=horizon.value,
            target_version=target_version,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
