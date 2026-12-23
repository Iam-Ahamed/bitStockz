"""Controlled Continuous Learning, Pooled Universe Training & Prediction Outcome Ledger Service."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector
from app.engines.ml.features import (
    CLEAN_FEATURE_COLUMNS,
    CLEAN_FEATURE_SCHEMA_VERSION,
    REGIME_CODE_MAP,
)
from app.engines.ml.meta_labeling import (
    BEARISH,
    BULLISH,
    build_meta_label_dataset,
    horizon_barrier_geometry,
)
from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
from app.engines.ml.models_meta import MetaLabelModelSuite
from app.engines.ml.models_tabular import TabularModelSuite
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.monitoring.monitor import ModelMonitoringEngine
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.strategies.base import StrategyContext
from app.engines.strategies.registry import StrategyRegistry
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType
from app.services.mlops_prediction_store import (
    HORIZON_BAR_LAG,
    HORIZON_TIMEFRAME,
    MLOpsPredictionStore,
    estimate_roundtrip_cost_bps,
    get_shared_prediction_store,
)
from app.services.state_store import get_state_store

logger = get_logger(__name__)

DEFAULT_MLOPS_PATH = Path(__file__).resolve().parents[2] / "data" / "mlops_state.json"


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 5) -> float:
    if len(y_true) == 0:
        return 0.25
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(bins):
        mask = (y_prob >= edges[idx]) & (y_prob <= edges[idx + 1] if idx == bins - 1 else y_prob < edges[idx + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def _compute_strategy_expectancy_and_dd(
    y_prob: np.ndarray,
    fwd_ret_pct: np.ndarray,
    cost_pct: float,
    prob_threshold: float = 0.55,
    position_weight: float = 1.0,
) -> Dict[str, float]:
    """Compute cost-adjusted net expectancy & max drawdown on out-of-time predictions.

    Only long trades with calibrated ``p >= prob_threshold`` are simulated (matching live
    safety gating); if none qualify, falls back to evaluating all rows at threshold 0.50
    for honest diagnostics.
    """
    if len(y_prob) == 0 or len(fwd_ret_pct) == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "net_expectancy_pct": 0.0, "max_drawdown_pct": 0.0}

    mask = y_prob >= prob_threshold
    if int(np.sum(mask)) < 5:
        mask = y_prob >= 0.50
    if int(np.sum(mask)) == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "net_expectancy_pct": 0.0, "max_drawdown_pct": 0.0}

    trade_rets = fwd_ret_pct[mask] - cost_pct
    win_rate = float(np.mean(trade_rets > 0) * 100.0)
    expectancy = float(np.mean(trade_rets))

    # Compounded equity curve for max drawdown (scaled by position_weight for multi-slot portfolios)
    w_pos = float(np.clip(position_weight, 0.05, 1.0))
    eq = np.cumprod(np.clip(1.0 + w_pos * (trade_rets / 100.0), 0.01, 10.0))
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    drawdowns = ((peaks - eq) / np.maximum(peaks, 1e-9)) * 100.0
    max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

    return {
        "trades": int(np.sum(mask)),
        "win_rate_pct": round(win_rate, 2),
        "net_expectancy_pct": round(expectancy, 4),
        "max_drawdown_pct": round(max_dd, 2),
    }


def _stratified_metrics(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fwd_ret_pct: np.ndarray,
    cost_pct: float,
    group_col: str,
    max_groups: int = 25,
) -> Dict[str, Dict[str, Any]]:
    if group_col not in df_meta.columns or len(df_meta) == 0:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    groups = df_meta[group_col].astype(str).to_numpy()
    unique_vals, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)[:max_groups]
    for idx in order:
        key = str(unique_vals[idx])
        mask = groups == key
        cnt = int(np.sum(mask))
        if cnt < 3:
            continue
        yt = y_true[mask]
        yp = np.clip(y_prob[mask], 0.001, 0.999)
        fr = fwd_ret_pct[mask]
        acc = round(float(accuracy_score(yt, (yp >= 0.5).astype(int))), 4)
        brier = round(float(brier_score_loss(yt, yp)), 4)
        auc = round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) == 2 else None
        ece = _compute_ece(yt.astype(float), yp)
        sim = _compute_strategy_expectancy_and_dd(yp, fr, cost_pct=cost_pct, prob_threshold=0.55)
        out[key] = {
            "samples": cnt,
            "accuracy": acc,
            "roc_auc": auc,
            "brier_score": brier,
            "ece": ece,
            "net_expectancy_pct": sim["net_expectancy_pct"],
            "max_drawdown_pct": sim["max_drawdown_pct"],
            "trades": sim["trades"],
        }
    return out


def evaluate_challenger_gates(
    candidate_metrics: Dict[str, Any],
    champion_metrics: Optional[Dict[str, Any]] = None,
    *,
    min_samples: Optional[int] = None,
    min_oof_auc: Optional[float] = None,
    max_brier: Optional[float] = None,
    max_ece: Optional[float] = None,
    min_net_expectancy_pct: Optional[float] = None,
    max_drawdown_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate explicit predeclared promotion gates comparing challenger vs active champion."""
    settings = get_settings()
    req_samples = int(settings.MLOPS_MIN_PROMOTION_SAMPLES if min_samples is None else min_samples)
    req_auc = float(settings.MLOPS_MIN_OOF_AUC if min_oof_auc is None else min_oof_auc)
    lim_brier = float(settings.MLOPS_MAX_BRIER if max_brier is None else max_brier)
    lim_ece = float(settings.MLOPS_MAX_ECE if max_ece is None else max_ece)
    req_exp = float(settings.MLOPS_MIN_NET_EXPECTANCY_PCT if min_net_expectancy_pct is None else min_net_expectancy_pct)
    lim_dd = float(settings.MLOPS_MAX_DRAWDOWN_PCT if max_drawdown_pct is None else max_drawdown_pct)

    samples = int(candidate_metrics.get("samples") or 0)
    auc = float(candidate_metrics.get("validation_roc_auc") or 0.0)
    brier = float(candidate_metrics.get("brier_score") if candidate_metrics.get("brier_score") is not None else 1.0)
    ece = float(candidate_metrics.get("expected_calibration_error") if candidate_metrics.get("expected_calibration_error") is not None else 1.0)
    net_exp = float(candidate_metrics.get("net_expectancy_pct") if candidate_metrics.get("net_expectancy_pct") is not None else -999.0)
    max_dd = float(candidate_metrics.get("max_drawdown_pct") if candidate_metrics.get("max_drawdown_pct") is not None else 999.0)

    gates: Dict[str, Dict[str, Any]] = {
        "min_samples": {
            "passed": samples >= req_samples,
            "actual": samples,
            "threshold": req_samples,
        },
        "min_oof_auc": {
            "passed": auc >= req_auc,
            "actual": round(auc, 4),
            "threshold": req_auc,
        },
        "max_brier": {
            "passed": brier <= lim_brier,
            "actual": round(brier, 4),
            "threshold": lim_brier,
        },
        "max_ece": {
            "passed": ece <= lim_ece,
            "actual": round(ece, 4),
            "threshold": lim_ece,
        },
        "min_net_expectancy_pct": {
            "passed": net_exp >= req_exp,
            "actual": round(net_exp, 4),
            "threshold": req_exp,
        },
        "max_drawdown_pct": {
            "passed": max_dd <= lim_dd,
            "actual": round(max_dd, 2),
            "threshold": lim_dd,
        },
    }

    if champion_metrics:
        champ_auc = float(champion_metrics.get("validation_roc_auc") or 0.0)
        champ_brier = float(champion_metrics.get("brier_score") if champion_metrics.get("brier_score") is not None else 1.0)
        champ_exp = float(champion_metrics.get("net_expectancy_pct") if champion_metrics.get("net_expectancy_pct") is not None else -999.0)
        champ_dd = float(champion_metrics.get("max_drawdown_pct") if champion_metrics.get("max_drawdown_pct") is not None else 999.0)
        beats = (
            (auc >= champ_auc - 0.01)
            and (brier <= champ_brier + 0.02)
            and (net_exp >= champ_exp - 0.05)
            and (max_dd <= champ_dd + 5.0)
        )
        gates["beats_or_matches_champion"] = {
            "passed": beats,
            "actual": {"auc": round(auc, 4), "brier": round(brier, 4), "net_expectancy_pct": round(net_exp, 4), "max_dd_pct": round(max_dd, 2)},
            "champion": {"auc": round(champ_auc, 4), "brier": round(champ_brier, 4), "net_expectancy_pct": round(champ_exp, 4), "max_dd_pct": round(champ_dd, 2)},
        }

    failed = [name for name, g in gates.items() if not g["passed"]]
    all_passed = len(failed) == 0
    reason = (
        "All promotion gates passed."
        if all_passed
        else f"Rejected: failed gate(s) {', '.join(failed)}."
    )
    return {
        "passed": all_passed,
        "failed_gates": failed,
        "reason": reason,
        "gates": gates,
    }


class ContinuousLearningService:
    """Tracks universe-wide prediction outcomes, pooled models, calibration/drift & gated promotion."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        artifacts_root: Optional[Path] = None,
        data_engine: Optional[IndianStockDataEngine] = None,
        prediction_store: Optional[MLOpsPredictionStore] = None,
    ) -> None:
        self.state_path = state_path or DEFAULT_MLOPS_PATH
        self._store = get_state_store("mlops_state", self.state_path)
        self.prediction_store = prediction_store or get_shared_prediction_store()
        self.data_engine = data_engine or get_shared_data_engine()
        self.tech_engine = TechnicalAnalysisEngine()
        self.smc_engine = SmartMoneyConceptsEngine()
        self.regime_detector = QuantitativeRegimeDetector()
        self.model_manager = ModelManager(artifacts_root=artifacts_root)
        self.ml_engine = MLPredictionEngine(model_manager=self.model_manager)
        self.monitor = ModelMonitoringEngine()
        self.tabular_suite = TabularModelSuite()
        self._runtime_errors: List[Dict[str, str]] = []
        self._last_opportunity_state_flush: float = 0.0

    def _record_error(self, op: str, exc: Exception | str) -> None:
        err_msg = f"{type(exc).__name__}: {exc}" if isinstance(exc, Exception) else str(exc)
        entry = {"at": datetime.now(timezone.utc).isoformat(), "operation": op, "error": err_msg}
        self._runtime_errors.insert(0, entry)
        self._runtime_errors = self._runtime_errors[:25]
        logger.error("mlops_service_error", operation=op, error=err_msg)

    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            return {
                "predictions": [],
                "cycle_history": [],
                "shadow_candidates": [],
                "last_model_prediction_at": None,
                "last_successful_training_at": None,
                "last_labeling_at": None,
                "last_universe_cycle_at": None,
            }
        data.setdefault("predictions", [])
        data.setdefault("cycle_history", [])
        data.setdefault("shadow_candidates", [])
        data.setdefault("last_model_prediction_at", None)
        data.setdefault("last_successful_training_at", None)
        data.setdefault("last_labeling_at", None)
        data.setdefault("last_universe_cycle_at", None)
        return data

    def _save(self, state: Dict[str, Any]) -> None:
        # Operational summary cache only; durable universe history lives in mlops_predictions DB table.
        state["predictions"] = state["predictions"][:300]
        state["cycle_history"] = state["cycle_history"][:50]
        state["shadow_candidates"] = state["shadow_candidates"][:30]
        self._store.write(state)

    def resolve_universe_symbols(
        self,
        universe: Optional[str] = None,
        max_symbols: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Resolve universe symbols & sectors dynamically from the instrument registry."""
        settings = get_settings()
        preset = universe or settings.MLOPS_UNIVERSE or "NIFTY200"
        cap = int(max_symbols if max_symbols is not None else settings.MLOPS_POOLED_MAX_SYMBOLS)
        try:
            selected = StockEligibilityFilter.select_universe(
                registry=self.data_engine.registry,
                universe_preset=preset,
            )
            items = [
                {
                    "symbol": str(c.symbol).upper(),
                    "exchange": str(getattr(c, "exchange", "NSE") or "NSE").upper(),
                    "sector": str(getattr(c, "sector", "Unknown") or "Unknown"),
                }
                for c in selected
            ]
            if cap > 0:
                items = items[:cap]
            return items
        except Exception as exc:
            self._record_error("resolve_universe_symbols", exc)
            return []

    def record_opportunity(
        self,
        *,
        symbol: str,
        exchange: str = "NSE",
        horizon: str = "short_term",
        timeframe: Optional[str] = None,
        bar_timestamp_iso: str,
        entry_price: float,
        bullish_prob: Optional[float] = None,
        base_rate: Optional[float] = None,
        model_version: str = "unavailable",
        model_scope: str = "unavailable",
        model_agreement: Optional[float] = None,
        regime: str = "UNKNOWN",
        sector: Optional[str] = None,
        decision_tier: Optional[str] = None,
        action: Optional[str] = None,
        strategy_name: str = "ML_ENSEMBLE",
        gate_results: Optional[Dict[str, Any]] = None,
        feature_snapshot: Optional[Dict[str, Any]] = None,
        stop_loss: Optional[float] = None,
        target_1: Optional[float] = None,
        target_2: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist every scored opportunity (including IDEA, WAIT, and unavailable ML rows) durably."""
        rec, _ = self.prediction_store.record_opportunity(
            symbol=symbol,
            exchange=exchange,
            horizon=horizon,
            timeframe=timeframe,
            bar_timestamp_iso=bar_timestamp_iso,
            entry_price=entry_price,
            bullish_prob=bullish_prob,
            base_rate=base_rate,
            model_version=model_version,
            model_scope=model_scope,
            model_agreement=model_agreement,
            regime=regime,
            sector=sector,
            decision_tier=decision_tier,
            action=action,
            strategy_name=strategy_name,
            gate_results=gate_results,
            feature_snapshot=feature_snapshot,
            stop_loss=stop_loss,
            target_1=target_1,
            target_2=target_2,
        )
        # The durable prediction record above is written for every opportunity; only the
        # small operational state cache (last timestamp) used to be re-read and re-written
        # for every symbol, paying a Postgres round-trip + Redis lock each time. Throttle it
        # to at most one write per 15 s per process.
        now_mono = time.monotonic()
        if (now_mono - self._last_opportunity_state_flush) >= 15.0:
            now_iso = datetime.now(timezone.utc).isoformat()
            state = self._load()
            state["last_model_prediction_at"] = now_iso
            self._save(state)
            self._last_opportunity_state_flush = now_mono
        return rec

    def record_prediction(
        self,
        symbol: str,
        horizon: str,
        bullish_prob: float,
        model_agreement: float,
        regime: str,
        entry_price: float,
        bar_timestamp_iso: str,
        *,
        exchange: str = "NSE",
        sector: Optional[str] = None,
        model_version: str = "unknown",
        model_scope: str = "symbol",
        base_rate: Optional[float] = None,
        decision_tier: Optional[str] = None,
        action: Optional[str] = None,
        gate_results: Optional[Dict[str, Any]] = None,
        feature_snapshot: Optional[Dict[str, Any]] = None,
        stop_loss: Optional[float] = None,
        target_1: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Log a prediction awaiting horizon maturity (legacy state cache + durable DB store)."""
        # Persist durably first (idempotent)
        try:
            self.prediction_store.record_opportunity(
                symbol=symbol,
                exchange=exchange,
                horizon=horizon,
                bar_timestamp_iso=bar_timestamp_iso,
                entry_price=entry_price,
                bullish_prob=bullish_prob,
                base_rate=base_rate,
                model_version=model_version,
                model_scope=model_scope,
                model_agreement=model_agreement,
                regime=regime,
                sector=sector,
                decision_tier=decision_tier,
                action=action,
                gate_results=gate_results,
                feature_snapshot=feature_snapshot,
                stop_loss=stop_loss,
                target_1=target_1,
            )
        except Exception as exc:
            self._record_error("record_prediction_durable", exc)

        state = self._load()
        sym = symbol.upper()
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
            "timeframe": HORIZON_TIMEFRAME.get(horizon, "1d"),
            "bar_timestamp_iso": bar_timestamp_iso,
            "predicted_at": now_iso,
            "horizon_bars": HORIZON_BAR_LAG.get(horizon, 5),
            "entry_price": round(float(entry_price), 2),
            "bullish_prob": round(float(bullish_prob), 4),
            "predicted_direction": "UP" if bullish_prob >= 0.5 else "DOWN",
            "model_agreement": round(float(model_agreement), 4),
            "model_version": model_version,
            "model_scope": model_scope,
            "regime": regime,
            "verified": False,
            "actual_direction": None,
            "actual_return_pct": None,
            "outcome_recorded_at": None,
        }
        state["predictions"].insert(0, rec)
        self._save(state)
        return rec

    def label_mature_predictions(
        self,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
        now_utc: Optional[datetime] = None,
        limit: int = 1000,
    ) -> Dict[str, Any]:
        """Run durable cost-adjusted mature-label pipeline across all pending predictions."""
        def _fetch(sym: str, tf: str) -> Optional[pd.DataFrame]:
            period = "7d" if tf in ("1m", "3m", "5m") else ("1mo" if tf in ("15m", "30m", "1h") else "6mo")
            rep = self.data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=10)
            return rep.cleaned_df if rep.passed else None

        res = self.prediction_store.label_mature_predictions(
            data_fetcher=_fetch,
            df_by_symbol=df_by_symbol,
            now_utc=now_utc,
            limit=limit,
        )
        if res.get("status") == "OK":
            state = self._load()
            state["last_labeling_at"] = datetime.now(timezone.utc).isoformat()
            self._save(state)
        return res

    def verify_mature_outcomes(self, df_by_symbol: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Verify ONLY predictions whose full horizon window has completed using matching timeframe bars."""
        state = self._load()
        newly_verified = 0
        pending_count = 0

        for rec in state["predictions"]:
            if rec.get("verified"):
                continue
            sym = rec["symbol"]
            hor = rec.get("horizon", "short_term")
            tf = rec.get("timeframe") or HORIZON_TIMEFRAME.get(hor, "1d")
            df = df_by_symbol.get(sym) if df_by_symbol else None
            if df is None:
                period = "7d" if tf in ("1m", "3m", "5m") else ("1mo" if tf in ("15m", "30m", "1h") else "3mo")
                rep = self.data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=10)
                df = rep.cleaned_df if rep.passed else None
            if df is None or df.empty:
                pending_count += 1
                continue

            lag = int(rec.get("horizon_bars", 5))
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

    def train_and_evaluate_pooled_horizon(
        self,
        horizon: str = "short_term",
        symbols: Optional[List[str]] = None,
        *,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
        sector_by_symbol: Optional[Dict[str, str]] = None,
        nifty_df: Optional[pd.DataFrame] = None,
        force_retrain: bool = False,
        min_promotion_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Train a pooled multi-symbol model per horizon with chronological holdout & gated promotion.

        Steps:
        1. Build strictly causal feature frames across universe symbols.
        2. Pool into one chronologically sorted panel (never shuffled).
        3. Hold out the most recent ``MLOPS_HOLDOUT_RATIO`` time slice (true out-of-time test).
        4. Run purged + embargoed CV inside the train slice; calibrate OOF probabilities.
        5. Score the untouched holdout on AUC, accuracy, Brier, ECE, Indian-cost-adjusted
           net expectancy, max drawdown, and stratified slices (symbol/sector/regime).
        6. Save as a versioned shadow candidate first (``auto_promote_if_empty=False``).
        7. Promote ONLY when every explicit gate passes; preserve previous version for rollback.
        """
        settings = get_settings()
        h_val = str(horizon or "short_term").lower()
        fwd_bars = self.ml_engine.feature_engineer.horizon_forward_bars(h_val)
        eff_embargo = max(fwd_bars, int(settings.ML_EMBARGO_BARS))
        holdout_ratio = float(np.clip(settings.MLOPS_HOLDOUT_RATIO, 0.10, 0.30))

        # Resolve universe
        universe_meta: List[Dict[str, str]]
        if symbols:
            universe_meta = [
                {
                    "symbol": s.upper(),
                    "exchange": "NSE",
                    "sector": (sector_by_symbol or {}).get(s.upper(), "Unknown"),
                }
                for s in symbols
            ]
        else:
            universe_meta = self.resolve_universe_symbols()

        if len(universe_meta) < int(settings.MLOPS_POOLED_MIN_SYMBOLS) and not (df_by_symbol and len(df_by_symbol) >= 1):
            reason = f"Insufficient universe symbols ({len(universe_meta)} < {settings.MLOPS_POOLED_MIN_SYMBOLS}); active model retained."
            return {
                "horizon": h_val,
                "model_scope": "pooled",
                "status": "SKIPPED_INSUFFICIENT_SYMBOLS",
                "retrained": False,
                "deployed": False,
                "decision_reason": reason,
            }

        if nifty_df is None and not df_by_symbol:
            n_rep = self.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="2y", min_bars=40)
            nifty_df = n_rep.cleaned_df if n_rep.passed else None

        panel_X: List[pd.DataFrame] = []
        panel_y: List[pd.Series] = []
        panel_t1: List[pd.Series] = []
        panel_ret: List[pd.Series] = []
        panel_meta: List[pd.DataFrame] = []
        panel_cand_X: List[pd.DataFrame] = []
        panel_cand_y: List[pd.Series] = []
        panel_cand_w: List[pd.Series] = []
        panel_cand_side: List[pd.Series] = []
        panel_cand_ts: List[pd.Series] = []
        strategy_registry = StrategyRegistry()
        meta_geom = horizon_barrier_geometry(h_val)
        symbols_used: List[str] = []
        fetch_errors: List[Dict[str, str]] = []
        inv_regime = {float(v): k for k, v in REGIME_CODE_MAP.items()}

        enr_by_sym: Dict[str, pd.DataFrame] = {}
        sec_by_sym: Dict[str, str] = {}
        for item in universe_meta:
            sym = item["symbol"]
            sec = item.get("sector") or (sector_by_symbol or {}).get(sym, "Unknown")
            try:
                raw_df = df_by_symbol.get(sym) if df_by_symbol else None
                if raw_df is None:
                    tf = HORIZON_TIMEFRAME.get(h_val, "1d")
                    period = "60d" if tf in ("5m", "15m", "30m") else "5y"
                    rep = self.data_engine.fetch_ohlcv(sym, timeframe=tf, period=period, min_bars=80)
                    raw_df = rep.cleaned_df if rep.passed else None
                if raw_df is None or len(raw_df) < 80:
                    continue
                enr_by_sym[sym] = self.tech_engine.compute_dataframe(raw_df, benchmark_df=nifty_df)
                sec_by_sym[sym] = sec
            except Exception as exc:
                fetch_errors.append({"symbol": sym, "error": f"{type(exc).__name__}: {exc}"})
                self._record_error(f"pooled_feature_build:{sym}", exc)

        enr_by_sym = self.ml_engine.feature_engineer.enrich_cross_sectional_panel(enr_by_sym, sec_by_sym)

        for sym, enr in enr_by_sym.items():
            sec = sec_by_sym.get(sym, "Unknown")
            try:
                reg = self.regime_detector.detect(enr)
                ctx_meta = {"regime_code": REGIME_CODE_MAP.get(reg["regime"], 0.0)}
                X_s, y_dir_s, y_t1_s, y_fwd_ret_s, _ = self.ml_engine.feature_engineer.prepare_supervised_dataset(
                    enr,
                    horizon=h_val,
                    context_meta=ctx_meta,
                    feature_columns=CLEAN_FEATURE_COLUMNS,
                )
                if len(X_s) < 30:
                    continue
                reg_labels = [
                    inv_regime.get(float(c), reg["regime"]) for c in X_s["regime_code"].to_numpy(dtype=float)
                ] if "regime_code" in X_s.columns else [reg["regime"]] * len(X_s)
                meta_df = pd.DataFrame(
                    {
                        "timestamp": pd.to_datetime(X_s.index, utc=True),
                        "symbol": sym,
                        "sector": sec,
                        "regime": reg_labels,
                    }
                )
                panel_X.append(X_s.reset_index(drop=True))
                panel_y.append(y_dir_s.reset_index(drop=True))
                panel_t1.append(y_t1_s.reset_index(drop=True))
                panel_ret.append(y_fwd_ret_s.reset_index(drop=True))
                panel_meta.append(meta_df)
                symbols_used.append(sym)

                # Candidate-only meta-label dataset for this symbol
                try:
                    strat_ctx = StrategyContext(
                        symbol=sym,
                        timeframe=HORIZON_TIMEFRAME.get(h_val, "1d"),
                        enriched_df=enr,
                        technical={},
                        price_action={},
                        smc={},
                        ict={},
                        htf_bias={},
                        horizon=h_val,
                        market_regime=reg["regime"],
                    )
                    cand_s = strategy_registry.candidate_series(strat_ctx, horizon=h_val)
                    ds_meta = build_meta_label_dataset(enr, X_s, cand_s, meta_geom)
                    common_idx = ds_meta.y_meta.index.intersection(X_s.index)
                    if len(common_idx) > 0:
                        cand_mask = ds_meta.y_meta.loc[common_idx].notna() & (ds_meta.candidates.loc[common_idx] != 0)
                        if int(cand_mask.sum()) > 0:
                            c_idx = common_idx[cand_mask]
                            panel_cand_X.append(X_s.loc[c_idx].reset_index(drop=True))
                            panel_cand_y.append(ds_meta.y_meta.loc[c_idx].astype(int).reset_index(drop=True))
                            panel_cand_w.append(ds_meta.weights.loc[c_idx].astype(float).reset_index(drop=True))
                            panel_cand_side.append(ds_meta.candidates.loc[c_idx].astype(int).reset_index(drop=True))
                            panel_cand_ts.append(pd.Series(pd.to_datetime(c_idx, utc=True)))
                except Exception as meta_exc:
                    logger.debug("pooled_meta_cand_skip", symbol=sym, error=str(meta_exc))
            except Exception as exc:
                fetch_errors.append({"symbol": sym, "error": f"{type(exc).__name__}: {exc}"})
                self._record_error(f"pooled_feature_build:{sym}", exc)

        if not panel_X:
            return {
                "horizon": h_val,
                "model_scope": "pooled",
                "status": "SKIPPED_INSUFFICIENT_DATA",
                "retrained": False,
                "deployed": False,
                "symbols_used": [],
                "errors": fetch_errors,
                "decision_reason": "No valid symbol datasets available for pooled training; active model retained.",
            }

        X_all = pd.concat(panel_X, ignore_index=True)
        y_all = pd.concat(panel_y, ignore_index=True).astype(int)
        t1_all = pd.concat(panel_t1, ignore_index=True).astype(int)
        ret_all = pd.concat(panel_ret, ignore_index=True).astype(float)
        meta_all = pd.concat(panel_meta, ignore_index=True)

        # Sort strictly chronologically so no future observations leak into the training split
        order = np.argsort(meta_all["timestamp"].to_numpy())
        X_all = X_all.iloc[order].reset_index(drop=True)
        y_all = y_all.iloc[order].reset_index(drop=True)
        t1_all = t1_all.iloc[order].reset_index(drop=True)
        ret_all = ret_all.iloc[order].reset_index(drop=True)
        meta_all = meta_all.iloc[order].reset_index(drop=True)

        n_total = len(X_all)
        min_req = int(min_promotion_samples if min_promotion_samples is not None else settings.MLOPS_MIN_PROMOTION_SAMPLES)
        if n_total < 80 or y_all.nunique() < 2:
            return {
                "horizon": h_val,
                "model_scope": "pooled",
                "status": "SKIPPED_INSUFFICIENT_DATA",
                "retrained": False,
                "deployed": False,
                "samples": n_total,
                "symbols_used": symbols_used,
                "decision_reason": f"Pooled samples {n_total} insufficient for training/validation; active model retained.",
            }

        # Chronological split with panel-scaled purge gap between train and untouched out-of-time holdout
        n_syms_panel = max(1, len(symbols_used))
        panel_purge = fwd_bars * n_syms_panel
        panel_embargo = eff_embargo * n_syms_panel
        split_idx = int(n_total * (1.0 - holdout_ratio))
        purge_end = max(0, split_idx - panel_purge)
        X_train = X_all.iloc[:purge_end].reset_index(drop=True)
        y_train = y_all.iloc[:purge_end].reset_index(drop=True)
        t1_train = t1_all.iloc[:purge_end].reset_index(drop=True)
        X_hold = X_all.iloc[split_idx:].reset_index(drop=True)
        y_hold = y_all.iloc[split_idx:].reset_index(drop=True)
        ret_hold = ret_all.iloc[split_idx:].reset_index(drop=True)
        meta_hold = meta_all.iloc[split_idx:].reset_index(drop=True)

        if len(X_train) < 50 or len(X_hold) < 20 or y_train.nunique() < 2 or y_hold.nunique() < 2:
            return {
                "horizon": h_val,
                "model_scope": "pooled",
                "status": "SKIPPED_INSUFFICIENT_HOLDOUT",
                "retrained": False,
                "deployed": False,
                "samples": n_total,
                "symbols_used": symbols_used,
                "decision_reason": "Insufficient purged train/holdout split size or class balance; active model retained.",
            }

        # Fit & validate pooled ensemble (fast_mode=True uses XGB + LGBM + LogReg for scalable batch training)
        evals = self.tabular_suite.fit_and_evaluate(
            X_train,
            y_train,
            X_hold.iloc[[-1]],
            purge_gap=panel_purge,
            embargo_gap=panel_embargo,
            fast_mode=True,
        )
        raw_w = {
            k: max(0.01, ev.roc_auc - 0.45) * max(0.2, 1.0 - ev.brier_score * 2.0)
            for k, ev in evals.items()
        }
        w_sum = sum(raw_w.values()) or 1.0
        norm_w = {k: v / w_sum for k, v in raw_w.items()}

        # Predict on untouched chronological holdout
        hold_probs = np.zeros(len(X_hold), dtype=float)
        for name, ev in evals.items():
            hold_probs += ev.fitted_model.predict_proba(X_hold)[:, 1] * norm_w[name]
        hold_probs = np.clip(hold_probs, 0.01, 0.99)

        y_hold_np = y_hold.to_numpy(dtype=int)
        ret_hold_np = ret_hold.to_numpy(dtype=float)
        hold_acc = round(float(accuracy_score(y_hold_np, (hold_probs >= 0.5).astype(int))), 4)
        hold_auc = round(float(roc_auc_score(y_hold_np, hold_probs)), 4)
        hold_brier = round(float(brier_score_loss(y_hold_np, hold_probs)), 4)
        hold_ece = _compute_ece(y_hold_np.astype(float), hold_probs)

        cost_bps = estimate_roundtrip_cost_bps(horizon=h_val, entry_price=1000.0)
        cost_pct = cost_bps / 100.0
        sim = _compute_strategy_expectancy_and_dd(
            hold_probs,
            ret_hold_np,
            cost_pct=cost_pct,
            prob_threshold=0.55,
            position_weight=0.20,
        )

        strat_symbol = _stratified_metrics(meta_hold, y_hold_np, hold_probs, ret_hold_np, cost_pct, "symbol")
        strat_sector = _stratified_metrics(meta_hold, y_hold_np, hold_probs, ret_hold_np, cost_pct, "sector")
        strat_regime = _stratified_metrics(meta_hold, y_hold_np, hold_probs, ret_hold_np, cost_pct, "regime")

        cand_metrics = {
            "samples": n_total,
            "train_samples": len(X_train),
            "holdout_samples": len(X_hold),
            "symbols_count": len(symbols_used),
            "validation_accuracy": hold_acc,
            "validation_roc_auc": hold_auc,
            "brier_score": hold_brier,
            "expected_calibration_error": hold_ece,
            "positive_rate": round(float(y_all.mean()), 4),
            "cost_bps_assumed": round(cost_bps, 2),
            "net_expectancy_pct": sim["net_expectancy_pct"],
            "win_rate_pct": sim["win_rate_pct"],
            "max_drawdown_pct": sim["max_drawdown_pct"],
            "holdout_trades": sim["trades"],
        }

        versions_info = self.model_manager.list_versions(POOLED_SYMBOL, h_val)
        active_ver = versions_info.get("active_version")
        active_meta = next((v for v in versions_info.get("versions", []) if v.get("version") == active_ver), None)
        champ_metrics = active_meta.get("metrics") if active_meta else None

        gate_eval = evaluate_challenger_gates(
            candidate_metrics=cand_metrics,
            champion_metrics=champ_metrics,
            min_samples=min_req,
        )

        # Save challenger first WITHOUT auto-promotion (shadow candidate)
        ref_key = "xgboost" if "xgboost" in evals else next(iter(evals))
        imps = getattr(evals[ref_key].fitted_model, "feature_importances_", np.zeros(len(CLEAN_FEATURE_COLUMNS)))
        ranked_imps = sorted(zip(CLEAN_FEATURE_COLUMNS, imps), key=lambda x: abs(float(x[1])), reverse=True)[:12]
        feat_imp = {k: round(float(v), 4) for k, v in ranked_imps}

        t1_clf = None
        if t1_train.nunique() >= 2:
            try:
                from lightgbm import LGBMClassifier

                t1_clf = LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.04,
                    max_depth=4,
                    num_leaves=15,
                    min_child_samples=80,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    subsample=0.80,
                    colsample_bytree=0.70,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                )
                t1_clf.fit(X_train, t1_train)
            except Exception as exc:
                logger.warning("pooled_t1_clf_fit_failed", error=str(exc))
                t1_clf = None

        meta_models: Dict[str, Dict[str, Any]] = {}
        if panel_cand_X and len(meta_all) > purge_end > 0:
            try:
                purge_cutoff_ts = meta_all["timestamp"].iloc[purge_end - 1]
                cX = pd.concat(panel_cand_X, ignore_index=True)
                cy = pd.concat(panel_cand_y, ignore_index=True).astype(int)
                cw = pd.concat(panel_cand_w, ignore_index=True).astype(float)
                cs = pd.concat(panel_cand_side, ignore_index=True).astype(int)
                cts = pd.concat(panel_cand_ts, ignore_index=True)
                c_order = np.argsort(cts.to_numpy())
                cX = cX.iloc[c_order].reset_index(drop=True)
                cy = cy.iloc[c_order].reset_index(drop=True)
                cw = cw.iloc[c_order].reset_index(drop=True)
                cs = cs.iloc[c_order].reset_index(drop=True)
                cts = cts.iloc[c_order].reset_index(drop=True)

                meta_suite = MetaLabelModelSuite()
                for side_name, side_code in (("long", BULLISH), ("short", BEARISH)):
                    side_mask = (cts <= purge_cutoff_ts) & (cs == side_code)
                    n_side = int(side_mask.sum())
                    if n_side < 50:
                        continue
                    X_side = cX.loc[side_mask].reset_index(drop=True)
                    y_side = cy.loc[side_mask].reset_index(drop=True)
                    w_side = cw.loc[side_mask].reset_index(drop=True)
                    m_evals = meta_suite.fit_and_evaluate(
                        X_side,
                        y_side,
                        w_side,
                        X_side.iloc[[-1]],
                        side=side_name,
                        purge_gap=panel_purge,
                        embargo_gap=panel_embargo,
                        fast_mode=True,
                    )
                    if not m_evals:
                        continue
                    m_raw_w = {
                        k: max(0.01, ev.roc_auc - 0.45) * max(0.2, 1.0 - ev.brier_score * 2.0)
                        for k, ev in m_evals.items()
                    }
                    m_wsum = sum(m_raw_w.values()) or 1.0
                    m_norm = {k: v / m_wsum for k, v in m_raw_w.items()}
                    m_ref = m_evals.get("xgboost") or next(iter(m_evals.values()))
                    meta_models[side_name] = {
                        "models": {k: ev.fitted_model for k, ev in m_evals.items()},
                        "weights": m_norm,
                        "roc_auc": float(m_ref.roc_auc or 0.0),
                        "positive_rate": float(m_ref.positive_rate or 0.5),
                        "n_candidates": n_side,
                    }
            except Exception as exc:
                logger.warning("pooled_meta_models_fit_failed", error=str(exc))

        bundle = {
            "models": {k: ev.fitted_model for k, ev in evals.items()},
            "t1_clf": t1_clf,
            "meta_models": meta_models,
            "weights": norm_w,
            "feature_columns": CLEAN_FEATURE_COLUMNS,
            "feature_schema_version": CLEAN_FEATURE_SCHEMA_VERSION,
            "ret_dist_baseline": {
                "mean_pct": round(float(ret_all.mean()), 3),
                "p10_pct": round(float(np.percentile(ret_all, 10)), 3),
                "p50_pct": round(float(np.percentile(ret_all, 50)), 3),
                "p90_pct": round(float(np.percentile(ret_all, 90)), 3),
                "std_pct": round(float(ret_all.std(ddof=1)), 3),
            },
            "metrics": cand_metrics,
            "positive_rate": cand_metrics["positive_rate"],
            "production_ready": gate_eval["passed"],
        }

        saved_meta = self.model_manager.save_and_track(
            symbol=POOLED_SYMBOL,
            horizon=h_val,
            model_bundle=bundle,
            metrics=cand_metrics,
            feature_importance=feat_imp,
            baseline_features=X_train,
            params={
                "model_scope": "pooled",
                "horizon": h_val,
                "symbols_count": len(symbols_used),
                "purge_bars": fwd_bars,
                "embargo_bars": eff_embargo,
                "holdout_ratio": holdout_ratio,
                "cost_bps_assumed": round(cost_bps, 2),
                "shadow_enabled": bool(settings.MLOPS_SHADOW_ENABLED),
            },
            production_ready=False,
            auto_promote_if_empty=False,
            promotion_report={
                "gate_eval": gate_eval,
                "by_symbol": strat_symbol,
                "by_sector": strat_sector,
                "by_regime": strat_regime,
            },
        )
        cand_ver = saved_meta["version"]
        deployed = False
        if gate_eval["passed"]:
            self.model_manager.promote_version(
                symbol=POOLED_SYMBOL,
                horizon=h_val,
                target_version=cand_ver,
                reason=gate_eval["reason"],
            )
            deployed = True
            decision_reason = f"Pooled candidate {cand_ver} passed all gates and was promoted."
        else:
            decision_reason = f"Pooled candidate {cand_ver} saved in shadow (NOT promoted): {gate_eval['reason']}"

        state = self._load()
        now_iso = datetime.now(timezone.utc).isoformat()
        if deployed:
            state["last_successful_training_at"] = now_iso
        shadow_entry = {
            "symbol": POOLED_SYMBOL,
            "horizon": h_val,
            "version": cand_ver,
            "evaluated_at": now_iso,
            "deployed": deployed,
            "reason": decision_reason,
            "gate_eval": gate_eval,
            "metrics": cand_metrics,
        }
        state["shadow_candidates"].insert(0, shadow_entry)
        self._save(state)

        return {
            "horizon": h_val,
            "model_scope": "pooled",
            "status": "PROMOTED" if deployed else "REJECTED_SHADOW",
            "retrained": True,
            "deployed": deployed,
            "candidate_version": cand_ver,
            "active_version": cand_ver if deployed else active_ver,
            "previous_active_version": active_ver if deployed else None,
            "symbols_used": symbols_used,
            "metrics": cand_metrics,
            "gate_eval": gate_eval,
            "by_symbol": strat_symbol,
            "by_sector": strat_sector,
            "by_regime": strat_regime,
            "errors": fetch_errors,
            "decision_reason": decision_reason,
        }

    def run_universe_learning_cycle(
        self,
        horizons: Optional[List[str]] = None,
        universe: Optional[str] = None,
        force_retrain: bool = False,
        max_symbols: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Nightly post-close batch cycle: label mature predictions + train/validate pooled models."""
        settings = get_settings()
        target_horizons = horizons or [
            h.strip().lower() for h in (settings.MLOPS_HORIZONS or "short_term").split(",") if h.strip()
        ]
        universe_items = self.resolve_universe_symbols(universe=universe, max_symbols=max_symbols)
        symbols = [u["symbol"] for u in universe_items]
        sectors = {u["symbol"]: u["sector"] for u in universe_items}

        labeling_res = self.label_mature_predictions()
        horizon_results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        if labeling_res.get("status") == "ERROR":
            errors.append({"stage": "labeling", "error": str(labeling_res.get("error"))})

        for hor in target_horizons:
            try:
                res = self.train_and_evaluate_pooled_horizon(
                    horizon=hor,
                    symbols=symbols,
                    sector_by_symbol=sectors,
                    force_retrain=force_retrain,
                )
                horizon_results.append(res)
            except Exception as exc:
                self._record_error(f"universe_cycle:{hor}", exc)
                errors.append({"stage": f"train:{hor}", "error": f"{type(exc).__name__}: {exc}"})
                horizon_results.append(
                    {
                        "horizon": hor,
                        "model_scope": "pooled",
                        "status": "FAILED",
                        "deployed": False,
                        "decision_reason": f"Training failed: {type(exc).__name__}: {exc}",
                    }
                )

        now_iso = datetime.now(timezone.utc).isoformat()
        summary = {
            "timestamp": now_iso,
            "universe": universe or settings.MLOPS_UNIVERSE,
            "symbols_requested": len(symbols),
            "horizons": target_horizons,
            "labeling": labeling_res,
            "horizon_results": horizon_results,
            "errors": errors,
            "status": "FAILED" if errors and not any(r.get("deployed") for r in horizon_results) else "COMPLETED",
        }
        state = self._load()
        state["last_universe_cycle_at"] = now_iso
        state["cycle_history"].insert(
            0,
            {
                "symbol": POOLED_SYMBOL,
                "horizon": ",".join(target_horizons),
                "regime": "UNIVERSE_BATCH",
                "timestamp": now_iso,
                "verification": labeling_res,
                "retrained": any(r.get("retrained") for r in horizon_results),
                "candidate_version": next((r.get("candidate_version") for r in horizon_results if r.get("candidate_version")), None),
                "deployed": any(r.get("deployed") for r in horizon_results),
                "decision_reason": "; ".join(f"{r.get('horizon')}: {r.get('decision_reason')}" for r in horizon_results),
                "steps_executed": [
                    f"1. Resolved {len(symbols)} symbols from {summary['universe']}",
                    f"2. Labeled {labeling_res.get('newly_labeled', 0)} mature predictions ({labeling_res.get('pending_incomplete_horizon', 0)} pending)",
                    f"3. Evaluated {len(horizon_results)} pooled horizon model(s)",
                ],
            },
        )
        self._save(state)
        return summary

    def get_paper_trade_summary(self) -> Dict[str, Any]:
        """Return paper-trade execution metrics (kept strictly separate from prediction labels)."""
        try:
            from app.services.portfolio_service import get_shared_portfolio_service

            ps = get_shared_portfolio_service()
            perf = ps.compute_paper_performance()
            net_pnl = round(sum(m.pnl for m in perf.monthly_performance), 2)
            expectancy_inr = round(net_pnl / perf.total_trades, 2) if perf.total_trades > 0 else 0.0
            return {
                "available": True,
                "separation_note": "Paper-trade execution fills & P&L are tracked separately from market-prediction outcome labels.",
                "total_closed_trades": perf.total_trades,
                "win_rate_pct": perf.win_rate_pct,
                "total_net_pnl_inr": net_pnl,
                "profit_factor": perf.profit_factor,
                "expectancy_inr": expectancy_inr,
                "expectancy_pct": perf.expectancy_pct,
                "max_drawdown_pct": perf.max_drawdown_pct,
            }
        except Exception as exc:
            self._record_error("get_paper_trade_summary", exc)
            return {
                "available": False,
                "separation_note": "Paper-trade execution fills & P&L are tracked separately from market-prediction outcome labels.",
                "error": f"{type(exc).__name__}: {exc}",
            }

    def get_monitoring_summary(self, symbol: str = "RELIANCE", horizon: str = "short_term") -> Dict[str, Any]:
        """Compute live classification/calibration/drift metrics + durable coverage + version registry."""
        state = self._load()
        verified = [p for p in state["predictions"] if p.get("verified")]
        sym_verified = [p for p in verified if p["symbol"] == symbol.upper()] or verified

        y_true = [1 if p.get("actual_direction") == "UP" else 0 for p in sym_verified]
        y_prob = [float(p.get("bullish_prob", 0.5)) for p in sym_verified]
        agreements = [float(p.get("model_agreement", 0.0)) for p in sym_verified]

        versions_info = self.model_manager.list_versions(symbol.upper(), horizon)
        pooled_versions_info = self.model_manager.list_versions(POOLED_SYMBOL, horizon)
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
                X, _, _, _, _ = self.ml_engine.feature_engineer.prepare_supervised_dataset(enr, horizon=horizon)
                if not X.empty:
                    if active_ver:
                        feature_drift = self.model_manager.check_drift(symbol.upper(), horizon, X.tail(30))
                    elif pooled_versions_info.get("active_version"):
                        feature_drift = self.model_manager.check_drift(POOLED_SYMBOL, horizon, X.tail(30))
        except Exception as exc:
            self._record_error("drift_check", exc)

        durable = self.prediction_store.get_coverage_and_breakdowns()
        combined_errors = (self._runtime_errors + self.prediction_store.get_errors())[:20]

        cov = durable.get("coverage") or {}
        total_logged = int(cov.get("total_predictions") or 0) or len(state["predictions"])
        verified_count = int(cov.get("mature_count") or 0) if durable.get("available") else len(verified)
        pending_count = int(cov.get("pending_count") or 0) if durable.get("available") else (len(state["predictions"]) - len(verified))

        return {
            "symbol": symbol.upper(),
            "horizon": horizon,
            "last_model_prediction_at": cov.get("last_prediction_at") or state.get("last_model_prediction_at"),
            "last_successful_training_at": state.get("last_successful_training_at"),
            "last_labeling_at": state.get("last_labeling_at"),
            "last_universe_cycle_at": state.get("last_universe_cycle_at"),
            "total_predictions_logged": total_logged,
            "verified_outcomes_count": verified_count,
            "pending_outcomes_count": pending_count,
            "performance_metrics": perf_metrics,
            "feature_drift": feature_drift,
            "registry": versions_info,
            "pooled_registry": pooled_versions_info,
            "coverage": cov,
            "breakdown_by_horizon": durable.get("by_horizon", {}),
            "breakdown_by_sector": durable.get("by_sector", {}),
            "breakdown_by_regime": durable.get("by_regime", {}),
            "breakdown_by_symbol": durable.get("by_symbol", {}),
            "shadow_candidates": state.get("shadow_candidates", [])[:15],
            "paper_trade_summary": self.get_paper_trade_summary(),
            "last_errors": combined_errors,
            "recent_cycles": state.get("cycle_history", [])[:10],
            "recent_predictions": [
                {**p, "bullish_prob": None}
                if p.get("bullish_prob") is not None
                and not self.model_manager.is_version_production_ready(
                    str(p.get("symbol", "")),
                    str(p.get("horizon", "short_term")),
                    p.get("model_version"),
                    p.get("model_scope"),
                )
                else p
                for p in state["predictions"][:15]
            ],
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
        X, y_dir, _, y_fwd_ret, _ = self.ml_engine.feature_engineer.prepare_supervised_dataset(enriched, horizon=h_val)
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
                model_version=str(pred_summary.get("model_version") or "online_cv"),
                model_scope=str(pred_summary.get("model_scope") or "symbol"),
                base_rate=pred_summary.get("positive_rate"),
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
            cand_auc = float(pred_summary.get("validation_roc_auc") or 0.0)
            cand_acc = float(pred_summary.get("validation_accuracy") or 0.0)
            cand_brier = float(pred_summary.get("brier_score") or 0.25)
            cand_ece = float(pred_summary.get("expected_calibration_error") or 0.25)
            cand_ready = bool(pred_summary.get("production_ready"))
            steps_executed.append(f"7-8. Trained & validated candidate (OOF AUC={cand_auc:.3f}, Brier={cand_brier:.3f})")

            active_ver = mon_before["registry"].get("active_version")
            active_meta = next((v for v in mon_before["registry"].get("versions", []) if v.get("version") == active_ver), None)
            prod_auc = float(active_meta["metrics"].get("validation_roc_auc", 0.0)) if active_meta else 0.0
            prod_brier = float(active_meta["metrics"].get("brier_score", 0.25)) if active_meta else 0.25

            improves_or_matches = (not has_active) or (cand_auc >= prod_auc - 0.01 and cand_brier <= prod_brier + 0.02)
            deploy_ok = cand_ready and improves_or_matches

            meta = self.model_manager.save_and_track(
                symbol=sym,
                horizon=h_val,
                model_bundle=fitted_bundle,
                metrics={
                    "validation_accuracy": cand_acc,
                    "validation_roc_auc": cand_auc,
                    "brier_score": cand_brier,
                    "expected_calibration_error": cand_ece,
                    "samples": float(pred_summary.get("samples") or 0),
                },
                feature_importance=pred_summary.get("shap_drivers", {}),
                baseline_features=feat_df,
                params={"horizon": h_val, "regime": regime_info["regime"], "controlled_pipeline": True},
                production_ready=deploy_ok,
                auto_promote_if_empty=False,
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
