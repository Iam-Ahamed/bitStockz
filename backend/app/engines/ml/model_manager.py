"""MLflow Experiment Tracking, Versioned Model Registry, Rollback & Drift Detection."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import mlflow
import pandas as pd

from app.core.logging import get_logger
from app.engines.monitoring.monitor import ModelMonitoringEngine

logger = get_logger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / "artifacts"
MLRUNS_DIR = ARTIFACTS_DIR / "mlruns"
MODELS_DIR = ARTIFACTS_DIR / "models"


class ModelManager:
    """Manages MLflow runs, versioned artifacts, production readiness, rollback & drift checks."""

    def __init__(self, artifacts_root: Optional[Path] = None) -> None:
        root = (artifacts_root or ARTIFACTS_DIR).resolve()
        self.mlruns_dir = root / "mlruns"
        self.models_dir = root / "models"
        self.mlflow_db = root / "mlflow.db"
        self.mlruns_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = ModelMonitoringEngine()

        mlflow.set_tracking_uri(f"sqlite:///{self.mlflow_db.as_posix()}")

    def _model_dir(self, symbol: str, horizon: str) -> Path:
        clean_sym = "".join(ch for ch in symbol.upper().strip() if ch.isalnum() or ch in "._&-")
        clean_hor = "".join(ch for ch in horizon.lower().strip() if ch.isalnum() or ch == "_")
        if not clean_sym or not clean_hor or ".." in clean_sym or ".." in clean_hor:
            raise ValueError("Invalid symbol or horizon path component.")
        target = (self.models_dir / clean_sym / clean_hor).resolve()
        if not target.is_relative_to(self.models_dir.resolve()):
            raise ValueError("Path traversal detected in model registry lookup.")
        return target

    def _next_version(self, base_dir: Path) -> str:
        existing = [d.name for d in base_dir.glob("v*") if d.is_dir() and d.name[1:].isdigit()]
        nums = [int(v[1:]) for v in existing]
        return f"v{(max(nums) + 1) if nums else 1}"

    def save_and_track(
        self,
        symbol: str,
        horizon: str,
        model_bundle: Dict[str, Any],
        metrics: Dict[str, float],
        feature_importance: Dict[str, float],
        baseline_features: pd.DataFrame,
        params: Dict[str, Any],
        production_ready: bool,
    ) -> Dict[str, Any]:
        """Log experiment to MLflow and persist a versioned disk bundle for rollback."""
        base_dir = self._model_dir(symbol, horizon)
        base_dir.mkdir(parents=True, exist_ok=True)
        version = self._next_version(base_dir)
        ver_dir = base_dir / version
        ver_dir.mkdir(parents=True, exist_ok=True)

        bundle_path = ver_dir / "ensemble_bundle.joblib"
        baseline_path = ver_dir / "baseline_features.parquet"
        meta_path = ver_dir / "metadata.json"

        joblib.dump(model_bundle, bundle_path)
        baseline_features.tail(250).to_csv(ver_dir / "baseline_features.csv", index=False)

        mlflow_run_id: Optional[str] = None
        try:
            mlflow.set_experiment(f"bitstockz_{symbol.upper()}_{horizon}")
            with mlflow.start_run(run_name=f"{symbol.upper()}_{horizon}_{version}") as run:
                mlflow_run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "symbol": symbol.upper(),
                        "horizon": horizon,
                        "version": version,
                        "production_ready": production_ready,
                        **{k: str(v) for k, v in params.items()},
                    }
                )
                for mk, mv in metrics.items():
                    if mv is not None:
                        mlflow.log_metric(mk, float(mv))
                mlflow.log_dict(feature_importance, "feature_importance.json")
                mlflow.log_artifact(str(bundle_path))
        except Exception as exc:
            logger.warning("mlflow_log_warning", error=str(exc))

        metadata = {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "version": version,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "production_ready": production_ready,
            "metrics": metrics,
            "feature_importance": feature_importance,
            "mlflow_run_id": mlflow_run_id,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        # Update active pointer when production_ready or if no active version exists yet
        active_file = base_dir / "active.json"
        if production_ready or not active_file.exists():
            active_file.write_text(json.dumps({"active_version": version, **metadata}, indent=2), encoding="utf-8")

        return metadata

    def list_versions(self, symbol: str, horizon: str) -> Dict[str, Any]:
        """List all persisted versions and active pointer for a symbol/horizon."""
        base_dir = self._model_dir(symbol, horizon)
        if not base_dir.exists():
            return {"symbol": symbol.upper(), "horizon": horizon, "active_version": None, "versions": []}

        active_file = base_dir / "active.json"
        active_ver = None
        if active_file.exists():
            active_ver = json.loads(active_file.read_text(encoding="utf-8")).get("active_version")

        versions: List[Dict[str, Any]] = []
        for d in sorted(base_dir.glob("v*")):
            meta_file = d / "metadata.json"
            if meta_file.exists():
                versions.append(json.loads(meta_file.read_text(encoding="utf-8")))

        return {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "active_version": active_ver,
            "versions": versions,
        }

    def load_active_bundle(self, symbol: str, horizon: str) -> Optional[Dict[str, Any]]:
        """Load the currently active versioned model bundle."""
        base_dir = self._model_dir(symbol, horizon)
        active_file = base_dir / "active.json"
        if not active_file.exists():
            return None
        active_ver = json.loads(active_file.read_text(encoding="utf-8")).get("active_version")
        if not active_ver:
            return None
        bundle_path = base_dir / active_ver / "ensemble_bundle.joblib"
        if not bundle_path.exists():
            return None
        return joblib.load(bundle_path)

    def rollback_to_version(self, symbol: str, horizon: str, target_version: str) -> Dict[str, Any]:
        """Roll back active pointer to a previously validated version."""
        base_dir = self._model_dir(symbol, horizon)
        ver_dir = base_dir / target_version
        meta_file = ver_dir / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"Version {target_version} not found for {symbol}/{horizon}.")
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        active_file = base_dir / "active.json"
        active_file.write_text(json.dumps({"active_version": target_version, **metadata}, indent=2), encoding="utf-8")
        return {"rolled_back_to": target_version, **metadata}

    def check_drift(self, symbol: str, horizon: str, recent_features: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate feature distribution PSI drift against active baseline."""
        base_dir = self._model_dir(symbol, horizon)
        active_file = base_dir / "active.json"
        if not active_file.exists():
            return {"status": "NO_BASELINE", "max_psi": 0.0, "feature_psi": {}}
        active_ver = json.loads(active_file.read_text(encoding="utf-8")).get("active_version")
        baseline_csv = base_dir / str(active_ver) / "baseline_features.csv"
        if not baseline_csv.exists():
            return {"status": "NO_BASELINE", "max_psi": 0.0, "feature_psi": {}}
        baseline_df = pd.read_csv(baseline_csv)
        return self.monitor.evaluate_feature_drift(baseline_df, recent_features)
