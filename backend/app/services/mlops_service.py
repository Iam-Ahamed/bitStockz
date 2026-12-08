"""Controlled Continuous Learning & Prediction Outcome Ledger Service."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.model_manager import ModelManager
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.monitoring.monitor import ModelMonitoringEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType
from app.services.state_store import get_state_store

DEFAULT_MLOPS_PATH = Path(__file__).resolve().parents[2] / "data" / "mlops_state.json"

HORIZON_BAR_LAG = {
    "scalping": 3,
    "intraday": 4,
    "short_term": 5,
    "swing": 15,
}


class ContinuousLearningService:
    """Tracks live prediction outcomes, monitors calibration/drift & gates candidate deployments."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        artifacts_root: Optional[Path] = None,
        data_engine: Optional[IndianStockDataEngine] = None,
    ) -> None:
        self.state_path = state_path or DEFAULT_MLOPS_PATH
        self._store = get_state_store("mlops_state", self.state_path)
        self.data_engine = data_engine or get_shared_data_engine()
        self.tech_engine = TechnicalAnalysisEngine()
        self.smc_engine = SmartMoneyConceptsEngine()
        self.regime_detector = QuantitativeRegimeDetector()
        self.ml_engine = MLPredictionEngine()
        self.model_manager = ModelManager(artifacts_root=artifacts_root)
        self.monitor = ModelMonitoringEngine()

    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            return {
                "predictions": [],
                "cycle_history": [],
                "last_model_prediction_at": None,
                "last_successful_training_at": None,
            }
        data.setdefault("predictions", [])
        data.setdefault("cycle_history", [])
        data.setdefault("last_model_prediction_at", None)
        data.setdefault("last_successful_training_at", None)
        return data

    def _save(self, state: Dict[str, Any]) -> None:
        state["predictions"] = state["predictions"][:300]
        state["cycle_history"] = state["cycle_history"][:50]
        self._store.write(state)

    def record_prediction(
        self,
        symbol: str,
        horizon: str,
        bullish_prob: float,
        model_agreement: float,
        regime: str,
        entry_price: float,
        bar_timestamp_iso: str,
    ) -> Dict[str, Any]:
        """Log a prediction awaiting horizon maturity before verification."""
        state = self._load()
        sym = symbol.upper()
        # Avoid duplicate entry for same symbol, horizon & bar timestamp
        existing = next(
            (
                p
                for p in state["predictions"]
                if p["symbol"] == sym and p["horizon"] == horizon and p["bar_timestamp_iso"] == bar_timestamp_iso
            ),
            None,
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        state["last_model_prediction_at"] = now_iso
        if existing is not None:
            self._save(state)
            return existing

        rec = {
            "prediction_id": f"PRD-{uuid.uuid4().hex[:8].upper()}",
            "symbol": sym,
            "horizon": horizon,
            "timeframe": "5m" if horizon == "scalping" else ("15m" if horizon == "intraday" else "1d"),
            "bar_timestamp_iso": bar_timestamp_iso,
            "predicted_at": now_iso,
            "horizon_bars": HORIZON_BAR_LAG.get(horizon, 5),
            "entry_price": round(float(entry_price), 2),
            "bullish_prob": round(float(bullish_prob), 4),
            "predicted_direction": "UP" if bullish_prob >= 0.5 else "DOWN",
            "model_agreement": round(float(model_agreement), 4),
            "regime": regime,
            "verified": False,
            "actual_direction": None,
            "actual_return_pct": None,
            "outcome_recorded_at": None,
        }
        state["predictions"].insert(0, rec)
        self._save(state)
        return rec

    def verify_mature_outcomes(self, df_by_symbol: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Verify ONLY predictions whose full horizon window has completed using matching timeframe bars."""
        import pandas as pd

        state = self._load()
        newly_verified = 0
        pending_count = 0

        for rec in state["predictions"]:
            if rec.get("verified"):
                continue
            sym = rec["symbol"]
            hor = rec.get("horizon", "short_term")
            tf = rec.get("timeframe") or ("5m" if hor == "scalping" else ("15m" if hor == "intraday" else "1d"))
            df = df_by_symbol.get(sym) if df_by_symbol else None
            if df is None:
                period = "7d" if tf in ("1m", "3m", "5m") else ("1mo" if tf in ("15m", "30m", "1h") else "3mo")
                rep = self.data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=10)
                df = rep.cleaned_df if rep.passed else None
            if df is None or df.empty:
                pending_count += 1
                continue

            lag = int(rec.get("horizon_bars", 5))
            # Count bars strictly after full prediction timestamp (not truncated calendar day)
            try:
                pred_ts = pd.Timestamp(rec["bar_timestamp_iso"])
                if pred_ts.tzinfo is None:
                    pred_ts = pred_ts.tz_localize("Asia/Kolkata")
                idx_norm = df.index
                if isinstance(idx_norm, pd.DatetimeIndex):
                    if idx_norm.tz is None:
                        idx_norm = idx_norm.tz_localize("Asia/Kolkata")
                    pred_ts = pred_ts.tz_convert(idx_norm.tz)
                    after_df = df[idx_norm > pred_ts]
                else:
                    after_df = df[df.index.astype(str) > str(rec["bar_timestamp_iso"])]
            except Exception:
                after_df = df[[str(idx)[:10] > str(rec["bar_timestamp_iso"])[:10] for idx in df.index]]
            if len(after_df) < lag:
                pending_count += 1
                continue

            exit_close = float(after_df.iloc[lag - 1]["close"])
            entry_px = float(rec["entry_price"])
            ret_pct = round(((exit_close / max(entry_px, 1e-6)) - 1.0) * 100.0, 2)
            rec["verified"] = True
            rec["actual_return_pct"] = ret_pct
            rec["actual_direction"] = "UP" if ret_pct > 0 else "DOWN"
            rec["outcome_recorded_at"] = datetime.now(timezone.utc).isoformat()
            newly_verified += 1

        self._save(state)
        return {
            "newly_verified": newly_verified,
            "pending_incomplete_horizon": pending_count,
            "total_verified": sum(1 for p in state["predictions"] if p.get("verified")),
        }

    def get_monitoring_summary(self, symbol: str = "RELIANCE", horizon: str = "short_term") -> Dict[str, Any]:
        """Compute live classification/calibration/drift metrics + version registry state."""
        state = self._load()
        verified = [p for p in state["predictions"] if p.get("verified")]
        sym_verified = [p for p in verified if p["symbol"] == symbol.upper()] or verified

        y_true = [1 if p.get("actual_direction") == "UP" else 0 for p in sym_verified]
        y_prob = [float(p.get("bullish_prob", 0.5)) for p in sym_verified]
        agreements = [float(p.get("model_agreement", 0.0)) for p in sym_verified]

        versions_info = self.model_manager.list_versions(symbol.upper(), horizon)
        active_ver = versions_info.get("active_version")
        active_meta = next((v for v in versions_info.get("versions", []) if v.get("version") == active_ver), None)
        baseline_acc = float(active_meta["metrics"].get("validation_accuracy", 0.52)) if active_meta and active_meta.get("metrics") else 0.52

        perf_metrics = self.monitor.compute_live_performance_metrics(
            y_true=y_true,
            y_prob=y_prob,
            model_agreements=agreements,
            baseline_accuracy=baseline_acc,
        )

        # Feature PSI drift check if active model baseline exists
        feature_drift: Dict[str, Any] = {"status": "NO_ACTIVE_BASELINE", "max_psi": 0.0}
        try:
            rep = self.data_engine.fetch_ohlcv(symbol.upper(), timeframe="1d", period="1y", min_bars=60)
            if rep.passed:
                enr = self.tech_engine.compute_dataframe(rep.cleaned_df)
                smc = self.smc_engine.analyze(enr)
                X, _, _, _, _ = self.ml_engine.feature_engineer.prepare_supervised_dataset(enr, horizon=horizon)
                if not X.empty and active_ver:
                    feature_drift = self.model_manager.check_drift(symbol.upper(), horizon, X.tail(30))
        except Exception:
            pass

        return {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "last_model_prediction_at": state.get("last_model_prediction_at"),
            "last_successful_training_at": state.get("last_successful_training_at"),
            "total_predictions_logged": len(state["predictions"]),
            "verified_outcomes_count": len(verified),
            "pending_outcomes_count": len(state["predictions"]) - len(verified),
            "performance_metrics": perf_metrics,
            "feature_drift": feature_drift,
            "registry": versions_info,
            "recent_cycles": state.get("cycle_history", [])[:10],
            "recent_predictions": state["predictions"][:15],
        }

    def run_controlled_learning_cycle(
        self,
        symbol: str = "RELIANCE",
        horizon: HorizonType = HorizonType.SHORT_TERM,
        force_retrain: bool = False,
    ) -> Dict[str, Any]:
        """Execute all 10 controlled continuous-learning steps without blind retraining."""
        steps_executed: List[str] = []
        sym = symbol.upper()
        h_val = horizon.value

        # Step 1: Collect historical market data
        rep = self.data_engine.fetch_ohlcv(sym, timeframe="1d", period="2y", min_bars=80)
        if not rep.passed or rep.cleaned_df.empty:
            return {"symbol": sym, "horizon": h_val, "status": "SKIPPED_INSUFFICIENT_DATA", "warnings": rep.warnings}
        steps_executed.append("1. Collected validated 2y OHLCV historical data")

        # Step 2: Generate causal technical + SMC + regime features
        nifty_rep = self.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="2y", min_bars=40)
        nifty_df = nifty_rep.cleaned_df if nifty_rep.passed else None
        enriched = self.tech_engine.compute_dataframe(rep.cleaned_df, benchmark_df=nifty_df)
        tech_sum = self.tech_engine.summarize(enriched)
        smc_sum = self.smc_engine.analyze(enriched)
        regime_info = self.regime_detector.detect(enriched)
        steps_executed.append("2. Generated technical, SMC & market regime features")

        # Step 3: Record current prediction (or evaluate latest)
        X, y_dir, _, _, _ = self.ml_engine.feature_engineer.prepare_supervised_dataset(enriched, horizon=h_val)
        pred_summary = self.ml_engine.predict_next(
            enriched_df=enriched,
            horizon=h_val,
            technical=tech_sum,
            smc=smc_sum,
            regime_info=regime_info,
        )
        fitted_bundle = pred_summary.pop("fitted_bundle", None)
        feat_df = pred_summary.pop("feature_matrix", None)

        if pred_summary.get("bullish_probability") is not None:
            self.record_prediction(
                symbol=sym,
                horizon=h_val,
                bullish_prob=float(pred_summary["bullish_probability"]),
                model_agreement=float(pred_summary.get("model_agreement") or 0.5),
                regime=str(regime_info["regime"]),
                entry_price=float(enriched["close"].iloc[-1]),
                bar_timestamp_iso=str(enriched.index[-1]),
            )
        steps_executed.append("3. Recorded calibrated model prediction")

        # Step 4: Verify ONLY mature outcomes whose horizon has passed
        verify_res = self.verify_mature_outcomes({sym: enriched})
        steps_executed.append(
            f"4. Verified {verify_res['newly_verified']} mature outcomes ({verify_res['pending_incomplete_horizon']} pending excluded from training)"
        )

        # Step 5 & 6: Evaluate active model & detect drift
        mon_before = self.get_monitoring_summary(sym, h_val)
        perf_drift = bool(mon_before["performance_metrics"].get("performance_drift_detected"))
        feat_drift_status = mon_before["feature_drift"].get("status", "HEALTHY")
        has_active = mon_before["registry"].get("active_version") is not None
        steps_executed.append(f"5-6. Evaluated metrics & drift (PSI={mon_before['feature_drift'].get('max_psi', 0)}, PerfDrift={perf_drift})")

        should_train = force_retrain or not has_active or perf_drift or feat_drift_status == "RETRAIN_RECOMMENDED"
        deployed = False
        candidate_version = None
        decision_reason = "No drift detected and active model healthy; skipped unnecessary retraining."

        if should_train and fitted_bundle is not None and feat_df is not None:
            # Step 7 & 8: Train & chronologically validate candidate
            cand_auc = float(pred_summary.get("validation_roc_auc") or 0.0)
            cand_acc = float(pred_summary.get("validation_accuracy") or 0.0)
            cand_brier = float(pred_summary.get("brier_score") or 0.25)
            cand_ready = bool(pred_summary.get("production_ready"))
            steps_executed.append(f"7-8. Trained & validated candidate (OOF AUC={cand_auc:.3f}, Brier={cand_brier:.3f})")

            # Step 9: Compare against active production model
            active_ver = mon_before["registry"].get("active_version")
            active_meta = next((v for v in mon_before["registry"].get("versions", []) if v.get("version") == active_ver), None)
            prod_auc = float(active_meta["metrics"].get("validation_roc_auc", 0.0)) if active_meta else 0.0
            prod_brier = float(active_meta["metrics"].get("brier_score", 0.25)) if active_meta else 0.25

            improves_or_matches = (not has_active) or (cand_auc >= prod_auc - 0.01 and cand_brier <= prod_brier + 0.02)
            # Step 10: Deploy ONLY if validation criteria met
            deploy_ok = cand_ready and improves_or_matches

            meta = self.model_manager.save_and_track(
                symbol=sym,
                horizon=h_val,
                model_bundle=fitted_bundle,
                metrics={
                    "validation_accuracy": cand_acc,
                    "validation_roc_auc": cand_auc,
                    "brier_score": cand_brier,
                    "samples": float(pred_summary.get("samples") or 0),
                },
                feature_importance=pred_summary.get("shap_drivers", {}),
                baseline_features=feat_df,
                params={"horizon": h_val, "regime": regime_info["regime"], "controlled_pipeline": True},
                production_ready=deploy_ok,
            )
            candidate_version = meta.get("version")
            deployed = deploy_ok

            if deploy_ok:
                state = self._load()
                state["last_successful_training_at"] = datetime.now(timezone.utc).isoformat()
                self._save(state)
                decision_reason = f"Candidate {candidate_version} passed validation & beat/matched production; deployed."
            else:
                decision_reason = (
                    f"Candidate {candidate_version} saved but NOT deployed "
                    f"(prod_ready={cand_ready}, cand_auc={cand_auc:.3f} vs prod={prod_auc:.3f}). Active model retained."
                )
            steps_executed.append(f"9-10. Comparison & Gated Deployment: {decision_reason}")
        else:
            steps_executed.append("7-10. Skipped candidate retraining cleanly (active model healthy)")

        cycle_summary = {
            "symbol": sym,
            "horizon": h_val,
            "regime": regime_info["regime"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "verification": verify_res,
            "retrained": should_train,
            "candidate_version": candidate_version,
            "deployed": deployed,
            "decision_reason": decision_reason,
            "steps_executed": steps_executed,
        }

        state = self._load()
        state["cycle_history"].insert(0, cycle_summary)
        self._save(state)
        return cycle_summary


_SHARED_MLOPS_SERVICE: Optional[ContinuousLearningService] = None


def get_shared_mlops_service() -> ContinuousLearningService:
    global _SHARED_MLOPS_SERVICE
    if _SHARED_MLOPS_SERVICE is None:
        _SHARED_MLOPS_SERVICE = ContinuousLearningService()
    return _SHARED_MLOPS_SERVICE
