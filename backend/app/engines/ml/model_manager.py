"""MLflow Experiment Tracking, Versioned Model Registry, Rollback & Drift Detection."""

import json
import shutil
import threading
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


POOLED_SYMBOL = "__POOLED__"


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
        # Loading a pickled ensemble bundle costs ~0.65 s; a scan asks for the same active
        # symbol/horizon bundle once per candidate. Cache it until the active pointer or
        # bundle file changes.
        self._bundle_cache: Dict[tuple[str, str], tuple[tuple, Dict[str, Any], Dict[str, Any]]] = {}
        self._bundle_cache_lock = threading.RLock()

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
        auto_promote_if_empty: bool = True,
        promotion_report: Optional[Dict[str, Any]] = None,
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

        metadata: Dict[str, Any] = {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "model_scope": "pooled" if symbol.upper() == POOLED_SYMBOL else "symbol",
            "version": version,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "production_ready": bool(production_ready),
            "metrics": metrics,
            "feature_importance": feature_importance,
            "params": params,
            "promotion_report": promotion_report,
            "mlflow_run_id": mlflow_run_id,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        # Update active pointer when production_ready, or legacy fallback if auto_promote_if_empty=True.
        active_file = base_dir / "active.json"
        if production_ready or (auto_promote_if_empty and not active_file.exists()):
            self.promote_version(
                symbol=symbol,
                horizon=horizon,
                target_version=version,
                reason="Auto-promoted on save (gates passed)" if production_ready else "Legacy initial active pointer",
            )

        return metadata

    def promote_version(
        self,
        symbol: str,
        horizon: str,
        target_version: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Promote a saved version to active, recording ``previous_active_version`` for rollback."""
        base_dir = self._model_dir(symbol, horizon)
        ver_dir = base_dir / target_version
        meta_file = ver_dir / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"Version {target_version} not found for {symbol}/{horizon}.")
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        active_file = base_dir / "active.json"
        prev_ver: Optional[str] = None
        if active_file.exists():
            try:
                prev_ver = json.loads(active_file.read_text(encoding="utf-8")).get("active_version")
            except Exception:
                prev_ver = None
        payload = {
            "active_version": target_version,
            "previous_active_version": prev_ver if prev_ver != target_version else None,
            "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
            "promotion_reason": reason,
            **metadata,
        }
        active_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._invalidate_bundle_cache(symbol, horizon)
        return payload

    def _invalidate_bundle_cache(self, symbol: str, horizon: str) -> None:
        key = (str(symbol).upper(), str(horizon).lower())
        with self._bundle_cache_lock:
            self._bundle_cache.pop(key, None)

    def list_versions(self, symbol: str, horizon: str) -> Dict[str, Any]:
        """List all persisted versions and active pointer for a symbol/horizon."""
        base_dir = self._model_dir(symbol, horizon)
        if not base_dir.exists():
            return {
                "symbol": symbol.upper(),
                "horizon": horizon,
                "active_version": None,
                "previous_active_version": None,
                "versions": [],
            }

        active_file = base_dir / "active.json"
        active_ver = None
        prev_ver = None
        if active_file.exists():
            active_data = json.loads(active_file.read_text(encoding="utf-8"))
            active_ver = active_data.get("active_version")
            prev_ver = active_data.get("previous_active_version")

        versions: List[Dict[str, Any]] = []
        for d in sorted(base_dir.glob("v*")):
            meta_file = d / "metadata.json"
            if meta_file.exists():
                versions.append(json.loads(meta_file.read_text(encoding="utf-8")))

        return {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "active_version": active_ver,
            "previous_active_version": prev_ver,
            "versions": versions,
        }

    def is_version_production_ready(
        self,
        symbol: str,
        horizon: str,
        version: Optional[str],
        model_scope: Optional[str] = None,
    ) -> bool:
        """Return True iff ``version`` is recorded with ``production_ready=True`` in metadata."""
        ver = str(version or "").strip()
        if not ver or ver.lower() in ("unavailable", "unknown", "none"):
            return False
        scope = str(model_scope or "").strip().lower()
        hor = str(horizon or "short_term").strip().lower()
        sym = str(symbol or "").strip().upper()
        if scope == "pooled":
            candidates = [POOLED_SYMBOL]
        elif scope == "symbol":
            candidates = [sym] if sym else []
        elif hor in ("short_term", "swing"):
            candidates = [POOLED_SYMBOL, sym] if sym else [POOLED_SYMBOL]
        else:
            candidates = [sym, POOLED_SYMBOL] if sym else [POOLED_SYMBOL]

        for cand in candidates:
            try:
                base_dir = self._model_dir(cand, hor)
            except ValueError:
                continue
            meta_file = base_dir / ver / "metadata.json"
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    return meta.get("production_ready") is True
                except Exception:
                    return False
            active_file = base_dir / "active.json"
            if active_file.exists():
                try:
                    active_meta = json.loads(active_file.read_text(encoding="utf-8"))
                    if active_meta.get("active_version") == ver:
                        return active_meta.get("production_ready") is True
                except Exception:
                    return False
        return False

    def get_active_version(self, symbol: str, horizon: str) -> Optional[str]:
        """Return the active bundle version by reading the pointer only (no bundle load)."""
        try:
            active_file = self._model_dir(symbol, horizon) / "active.json"
            if not active_file.exists():
                return None
            return json.loads(active_file.read_text(encoding="utf-8")).get("active_version")
        except Exception:
            return None

    def load_active_bundle_with_meta(self, symbol: str, horizon: str) -> tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Load the currently active versioned model bundle together with its metadata.

        The unpickled bundle is cached per (symbol, horizon) and invalidated whenever the
        active pointer or the bundle file moves/changes (promotion, rollback, retrain).
        """
        base_dir = self._model_dir(symbol, horizon)
        active_file = base_dir / "active.json"
        try:
            active_stat = active_file.stat()
        except OSError:
            self._invalidate_bundle_cache(symbol, horizon)
            return None, None
        try:
            active_meta = json.loads(active_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("model_active_meta_load_failed", symbol=symbol, horizon=horizon, error=str(exc))
            self._invalidate_bundle_cache(symbol, horizon)
            return None, None
        active_ver = active_meta.get("active_version")
        if not active_ver:
            self._invalidate_bundle_cache(symbol, horizon)
            return None, None
        bundle_path = base_dir / active_ver / "ensemble_bundle.joblib"
        try:
            bundle_stat = bundle_path.stat()
        except OSError:
            self._invalidate_bundle_cache(symbol, horizon)
            return None, None
        cache_key = (str(symbol).upper(), str(horizon).lower())
        signature = (
            active_ver,
            active_stat.st_mtime_ns,
            active_stat.st_size,
            bundle_stat.st_mtime_ns,
            bundle_stat.st_size,
        )
        with self._bundle_cache_lock:
            cached = self._bundle_cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                return cached[1], cached[2]
            try:
                bundle = joblib.load(bundle_path)
            except Exception as exc:
                logger.warning(
                    "model_bundle_unpickle_failed",
                    symbol=symbol,
                    horizon=horizon,
                    version=active_ver,
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._invalidate_bundle_cache(symbol, horizon)
                return None, None
            self._bundle_cache[cache_key] = (signature, bundle, active_meta)
            return bundle, active_meta

    def load_active_bundle(self, symbol: str, horizon: str) -> Optional[Dict[str, Any]]:
        """Load the currently active versioned model bundle."""
        bundle, _ = self.load_active_bundle_with_meta(symbol, horizon)
        return bundle

    def rollback_to_version(self, symbol: str, horizon: str, target_version: str) -> Dict[str, Any]:
        """Roll back active pointer to a previously validated version."""
        base_dir = self._model_dir(symbol, horizon).resolve()
        ver_dir = (base_dir / target_version).resolve()
        if ver_dir == base_dir or not ver_dir.is_relative_to(base_dir):
            raise ValueError(f"Invalid target_version path: {target_version!r}")
        meta_file = ver_dir / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"Version {target_version} not found for {symbol}/{horizon}.")
        payload = self.promote_version(
            symbol=symbol,
            horizon=horizon,
            target_version=target_version,
            reason=f"Manual/automated rollback to {target_version}",
        )
        return {"rolled_back_to": target_version, **payload}

    def rollback_to_previous(self, symbol: str, horizon: str) -> Dict[str, Any]:
        """Roll back to the last known-good version recorded in ``active.json``."""
        listing = self.list_versions(symbol, horizon)
        prev_ver = listing.get("previous_active_version")
        if not prev_ver:
            raise ValueError(f"No previous active version available to roll back for {symbol}/{horizon}.")
        return self.rollback_to_version(symbol, horizon, str(prev_ver))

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
