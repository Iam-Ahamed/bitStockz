"""Train and promote saved ML bundles for a universe and horizon.

Each bundle is saved through ModelManager with:
  * out-of-sample metrics (accuracy, ROC AUC, Brier, calibration error),
  * the label base rate (``positive_rate``) so the ML veto uses a real hurdle,
  * calibration method and the fitted calibrator inside the ensemble bundle,
  * the baseline feature rows used for drift checks.

Promotion only happens when the bundle is production-ready (out-of-sample ROC AUC
above the predictor's threshold) unless ``--force`` is passed.

Usage (inside the backend image):
    python scripts/train_promote_universe.py --symbols INDIGO,AXISBANK
    python scripts/train_promote_universe.py --universe NIFTY200 --limit 200
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.analysis.snapshot import build_analysis_snapshot
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.ml.model_manager import ModelManager
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.registry import StrategyRegistry

logger = get_logger(__name__)

START_WITH = ("INDIGO", "AXISBANK")


def _ordered_symbols(universe: str, custom: List[str], limit: int) -> List[str]:
    if custom:
        symbols = [s.strip().upper() for s in custom if s.strip()]
    else:
        engine = IndianStockDataEngine()
        selected = StockEligibilityFilter.select_universe(
            registry=engine.registry, universe_preset=universe
        )
        symbols = [c.symbol.upper() for c in selected]

    seen = set()
    ordered: List[str] = []
    for sym in list(START_WITH) + symbols:
        if sym in symbols and sym not in seen:
            ordered.append(sym)
            seen.add(sym)
    return ordered[:limit] if limit > 0 else ordered


def _train_one(
    symbol: str,
    exchange: str,
    horizon: str,
    engine: IndianStockDataEngine,
    registry: StrategyRegistry,
    ml: MLPredictionEngine,
    manager: ModelManager,
    nifty_df: pd.DataFrame | None,
    force: bool,
) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        snapshot = build_analysis_snapshot(
            engine,
            symbol,
            horizon,
            exchange=exchange,
            benchmark_df=nifty_df,
        )
        ctx = StrategyContext(
            symbol=symbol,
            timeframe=snapshot.timeframe,
            enriched_df=snapshot.enriched,
            technical=snapshot.technical,
            price_action=snapshot.price_action,
            smc=snapshot.smc,
            ict=snapshot.ict,
            htf_bias=snapshot.htf_bias,
            horizon=horizon,
            market_regime=snapshot.regime,
            sector_momentum_pct=snapshot.sector_momentum_pct,
            event_risk_flags=list(snapshot.event_risk_flags),
            tick_size=snapshot.tick_size,
            daily_df=snapshot.daily_df,
            weekly_df=snapshot.weekly_df,
        )
        candidates = registry.candidate_series(ctx, horizon=horizon)
        result = ml.predict_next(
            enriched_df=snapshot.enriched,
            horizon=horizon,
            technical=snapshot.technical,
            smc=snapshot.smc,
            regime_info=snapshot.regime_info,
            symbol=symbol,
            use_saved_model=False,
            # Training must not use the inference-only fast mode: that path refuses to
            # train and returns no bundle when no saved model exists yet.
            fast_screener_mode=False,
            candidate_series=candidates,
        )
    except Exception as exc:  # noqa: BLE001
        return {"symbol": symbol, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    bundle = result.get("fitted_bundle")
    if not bundle or not bundle.get("models"):
        return {
            "symbol": symbol,
            "status": "skipped",
            "error": str(result.get("readiness_reason") or "no fitted bundle produced"),
        }

    metrics = dict(bundle.get("metrics") or {})
    positive_rate = result.get("positive_rate")
    if positive_rate is None:
        positive_rate = metrics.get("positive_rate")
    # The chain's ML veto reads this base rate as its hurdle. Store it inside the bundle
    # so a loaded bundle never falls back to a fixed 0.5.
    bundle["positive_rate"] = float(positive_rate) if positive_rate is not None else 0.5
    bundle["calibration_method"] = result.get("calibration_method") or metrics.get("calibration_method")
    metrics["positive_rate"] = bundle["positive_rate"]
    metrics["calibration_method"] = metrics.get("calibration_method") or bundle["calibration_method"]

    auc = float(result.get("validation_roc_auc") or 0.0)
    threshold = float(getattr(ml, "MIN_OOF_AUC_FOR_PRODUCTION", 0.55))
    production_ready = bool(result.get("production_ready")) or auc >= threshold
    if not production_ready and not force:
        return {
            "symbol": symbol,
            "status": "rejected",
            "reason": f"out-of-sample ROC AUC {auc:.3f} < {threshold:.2f}",
            "metrics": metrics,
        }

    feature_matrix = result.get("feature_matrix")
    baseline = (
        feature_matrix.tail(250)
        if isinstance(feature_matrix, pd.DataFrame) and not feature_matrix.empty
        else pd.DataFrame()
    )
    importance = {
        str(k): float(v)
        for k, v in (result.get("shap_drivers") or bundle.get("feature_importance") or {}).items()
    }
    metadata = manager.save_and_track(
        symbol=symbol,
        horizon=horizon,
        model_bundle=bundle,
        metrics={
            "validation_accuracy": result.get("validation_accuracy"),
            "validation_roc_auc": auc,
            "brier_score": result.get("brier_score"),
            "expected_calibration_error": result.get("expected_calibration_error"),
            "positive_rate": bundle["positive_rate"],
            "samples": result.get("samples"),
        },
        feature_importance=importance,
        baseline_features=baseline,
        params={
            "horizon": horizon,
            "model_type": result.get("model_type"),
            "calibration_method": bundle.get("calibration_method"),
            "training": "full_ensemble_training",
        },
        production_ready=production_ready,
    )
    return {
        "symbol": symbol,
        "status": "promoted" if production_ready else "saved_unpromoted",
        "version": metadata.get("version"),
        "auc": round(auc, 4),
        "positive_rate": bundle["positive_rate"],
        "calibration_method": bundle.get("calibration_method"),
        "seconds": round(time.perf_counter() - started, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and promote saved model bundles.")
    parser.add_argument("--universe", default="NIFTY200")
    parser.add_argument("--symbols", default="", help="Comma-separated symbols; overrides --universe order.")
    parser.add_argument("--limit", type=int, default=0, help="Max symbols to process (0 = all).")
    parser.add_argument("--horizon", default="short_term")
    parser.add_argument("--exchange", default="NSE")
    parser.add_argument("--force", action="store_true", help="Promote even when out-of-sample AUC is below the bar.")
    parser.add_argument(
        "--skip-promoted",
        action="store_true",
        help="Skip symbols that already have an active promoted bundle.",
    )
    args = parser.parse_args()

    settings = get_settings()
    custom = [s for s in args.symbols.split(",") if s.strip()]
    symbols = _ordered_symbols(args.universe, custom, args.limit)

    engine = IndianStockDataEngine()
    registry = StrategyRegistry()
    ml = MLPredictionEngine()
    manager = ModelManager()

    if args.skip_promoted:
        kept = []
        for sym in symbols:
            versions = manager.list_versions(sym, args.horizon)
            if versions.get("active_version"):
                continue
            kept.append(sym)
        symbols = kept
    print(f"symbols={len(symbols)} horizon={args.horizon} first={symbols[:5]}", flush=True)

    nifty_rep = engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="6mo", min_bars=25)
    nifty_df = nifty_rep.cleaned_df if nifty_rep.passed else None

    results: List[Dict[str, Any]] = []
    for idx, symbol in enumerate(symbols, start=1):
        row = _train_one(
            symbol, args.exchange, args.horizon, engine, registry, ml, manager,
            nifty_df, args.force,
        )
        row["index"] = idx
        results.append(row)
        print(json.dumps(row, default=str), flush=True)

    promoted = [r["symbol"] for r in results if r["status"] == "promoted"]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "horizon": args.horizon,
        "universe": args.universe,
        "requested": len(symbols),
        "promoted": len(promoted),
        "promoted_symbols": promoted,
        "rejected": sum(1 for r in results if r["status"] == "rejected"),
        "failed": sum(1 for r in results if r["status"] in ("failed", "skipped")),
        "min_oof_auc": float(getattr(ml, "MIN_OOF_AUC_FOR_PRODUCTION", 0.55)),
        "symbols": results,
    }
    report_path = Path(manager.models_dir).parent / "model_training_report.json"
    report_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"SUMMARY promoted={summary['promoted']} rejected={summary['rejected']} failed={summary['failed']}", flush=True)
    print(f"report={report_path}", flush=True)
    return 0 if promoted or not results else 1


if __name__ == "__main__":
    sys.exit(main())
