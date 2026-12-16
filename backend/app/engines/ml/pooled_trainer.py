"""Production-Grade Pooled Cross-Sectional ML Training Pipeline for short_term & swing."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.ml.features import CLEAN_FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION, FeatureEngineer
from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
from app.engines.ml.models_tabular import (
    calibrate_oof_probabilities,
    fit_regime_calibrators,
    purged_embargoed_date_splits,
)
from app.engines.screener.eligibility import StockEligibilityFilter
from app.engines.technical.indicators import TechnicalAnalysisEngine

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")


def compute_walk_forward_rank_metrics(
    dates: pd.Series,
    pred_scores: np.ndarray,
    fwd_ret_pct: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute cross-sectional daily IC, Rank-IC, and top-vs-bottom decile spread (%) on OOF rows."""
    if mask is not None:
        d_arr = pd.to_datetime(dates).iloc[mask].dt.normalize().to_numpy()
        p_arr = np.asarray(pred_scores, dtype=float)[mask]
        r_arr = np.asarray(fwd_ret_pct, dtype=float)[mask]
    else:
        d_arr = pd.to_datetime(dates).dt.normalize().to_numpy()
        p_arr = np.asarray(pred_scores, dtype=float)
        r_arr = np.asarray(fwd_ret_pct, dtype=float)

    if len(p_arr) < 20:
        return {"oof_ic": 0.0, "oof_rank_ic": 0.0, "oof_decile_spread_pct": 0.0, "oof_eval_days": 0}

    df = pd.DataFrame({"date": d_arr, "pred": p_arr, "ret": r_arr})
    ics: List[float] = []
    rank_ics: List[float] = []
    spreads: List[float] = []

    for _, grp in df.groupby("date", sort=True):
        if len(grp) < 10 or grp["pred"].nunique() < 3 or grp["ret"].nunique() < 3:
            continue
        ic_val, _ = pearsonr(grp["pred"], grp["ret"])
        ric_val, _ = spearmanr(grp["pred"], grp["ret"])
        if np.isfinite(ic_val):
            ics.append(float(ic_val))
        if np.isfinite(ric_val):
            rank_ics.append(float(ric_val))
        q90 = grp["pred"].quantile(0.90)
        q10 = grp["pred"].quantile(0.10)
        top_r = grp.loc[grp["pred"] >= q90, "ret"].mean()
        bot_r = grp.loc[grp["pred"] <= q10, "ret"].mean()
        if np.isfinite(top_r) and np.isfinite(bot_r):
            spreads.append(float(top_r - bot_r))

    return {
        "oof_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
        "oof_rank_ic": round(float(np.mean(rank_ics)), 4) if rank_ics else 0.0,
        "oof_decile_spread_pct": round(float(np.mean(spreads)), 4) if spreads else 0.0,
        "oof_eval_days": len(rank_ics),
    }


class PooledCrossSectionalTrainer:
    """Trains a pooled cross-sectional ensemble (T1-before-SL + Return Ranker) for 1d horizons."""

    def __init__(
        self,
        data_engine: Optional[IndianStockDataEngine] = None,
        model_manager: Optional[ModelManager] = None,
        feature_engineer: Optional[FeatureEngineer] = None,
    ) -> None:
        self.data_engine = data_engine or get_shared_data_engine()
        self.model_manager = model_manager or ModelManager()
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.tech_engine = TechnicalAnalysisEngine()

    @staticmethod
    def _clf_factories() -> Dict[str, Any]:
        return {
            "lightgbm": lambda: LGBMClassifier(
                n_estimators=180,
                learning_rate=0.035,
                max_depth=4,
                num_leaves=15,
                min_child_samples=80,
                reg_alpha=1.0,
                reg_lambda=5.0,
                subsample=0.80,
                colsample_bytree=0.70,
                random_state=42,
                n_jobs=2,
                verbose=-1,
            ),
            "xgboost": lambda: XGBClassifier(
                n_estimators=180,
                learning_rate=0.035,
                max_depth=4,
                min_child_weight=25,
                reg_alpha=1.0,
                reg_lambda=5.0,
                subsample=0.80,
                colsample_bytree=0.70,
                eval_metric="logloss",
                random_state=42,
                n_jobs=2,
            ),
            "catboost": lambda: CatBoostClassifier(
                iterations=200,
                learning_rate=0.04,
                depth=4,
                l2_leaf_reg=6.0,
                random_seed=42,
                thread_count=2,
                allow_writing_files=False,
                verbose=0,
            ),
        }

    @staticmethod
    def _ranker_factory():
        return LGBMRegressor(
            n_estimators=180,
            learning_rate=0.035,
            max_depth=4,
            num_leaves=15,
            min_child_samples=80,
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample=0.80,
            colsample_bytree=0.70,
            random_state=42,
            n_jobs=2,
            verbose=-1,
        )

    def _load_universe_dfs(
        self,
        universe: str = "NIFTY500",
        calendar_days: int = 540,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
        sector_by_symbol: Optional[Dict[str, str]] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], Optional[pd.DataFrame]]:
        if df_by_symbol is not None:
            secs = dict(sector_by_symbol or {s: "Unknown" for s in df_by_symbol})
            return dict(df_by_symbol), secs, None

        selected = StockEligibilityFilter.select_universe(
            registry=self.data_engine.registry,
            universe_preset=universe.upper(),
        )
        syms = [c.symbol.upper() for c in selected]
        secs = {c.symbol.upper(): str(c.sector or "Unknown") for c in selected}
        now_ist = datetime.now(tz=IST)
        start_d = (now_ist - timedelta(days=calendar_days)).date().isoformat()
        end_d = now_ist.date().isoformat()

        bhav_dfs = self.data_engine.bhavcopy_store.get_batch_dfs(syms, start_date=start_d, end_date=end_d)
        raw_by_sym: Dict[str, pd.DataFrame] = {s: df for s, df in bhav_dfs.items() if len(df) >= 80}

        nifty_rep = self.data_engine.fetch_ohlcv("NIFTY50", timeframe="1d", period="3y", min_bars=80)
        nifty_df = nifty_rep.cleaned_df if nifty_rep.passed else None
        return raw_by_sym, secs, nifty_df

    def train_and_promote(
        self,
        horizon: str = "short_term",
        universe: str = "NIFTY500",
        calendar_days: int = 540,
        n_splits: int = 4,
        min_oof_auc: float = 0.52,
        force_promote: bool = False,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
        sector_by_symbol: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Train pooled T1-before-SL ensemble + cross-sectional return ranker and save via ModelManager."""
        h_val = str(horizon or "short_term").lower()
        fwd_bars = self.feature_engineer.horizon_forward_bars(h_val)
        eff_embargo = max(fwd_bars, int(get_settings().ML_EMBARGO_BARS))

        raw_by_sym, secs, nifty_df = self._load_universe_dfs(
            universe=universe,
            calendar_days=calendar_days,
            df_by_symbol=df_by_symbol,
            sector_by_symbol=sector_by_symbol,
        )
        if not raw_by_sym:
            return {"horizon": h_val, "status": "SKIPPED_NO_DATA", "promoted": False}

        enr_by_sym: Dict[str, pd.DataFrame] = {}
        for sym, raw_df in raw_by_sym.items():
            try:
                enr_by_sym[sym] = self.tech_engine.compute_dataframe(raw_df, benchmark_df=nifty_df)
            except Exception:
                continue

        enr_by_sym = self.feature_engineer.enrich_cross_sectional_panel(enr_by_sym, secs)

        panel_X: List[pd.DataFrame] = []
        panel_t1: List[pd.Series] = []
        panel_ret: List[pd.Series] = []
        panel_ts: List[pd.Series] = []
        symbols_used: List[str] = []

        for sym, enr in enr_by_sym.items():
            try:
                X_s, _, y_t1_s, y_ret_s, _ = self.feature_engineer.prepare_supervised_dataset(
                    enr,
                    horizon=h_val,
                    feature_columns=CLEAN_FEATURE_COLUMNS,
                )
                if len(X_s) < 30:
                    continue
                panel_X.append(X_s.reset_index(drop=True))
                panel_t1.append(y_t1_s.reset_index(drop=True))
                panel_ret.append(y_ret_s.reset_index(drop=True))
                panel_ts.append(pd.Series(pd.to_datetime(X_s.index, utc=True)))
                symbols_used.append(sym)
            except Exception:
                continue

        if not panel_X:
            return {"horizon": h_val, "status": "SKIPPED_NO_SAMPLES", "promoted": False}

        X_all = pd.concat(panel_X, ignore_index=True)
        y_t1 = pd.concat(panel_t1, ignore_index=True).astype(int)
        y_ret = pd.concat(panel_ret, ignore_index=True).astype(float)
        ts_all = pd.concat(panel_ts, ignore_index=True)

        order = np.argsort(ts_all.to_numpy())
        X_all = X_all.iloc[order].reset_index(drop=True)
        y_t1 = y_t1.iloc[order].reset_index(drop=True)
        y_ret = y_ret.iloc[order].reset_index(drop=True)
        ts_all = ts_all.iloc[order].reset_index(drop=True)

        # Cross-sectional target rank [0, 1] per date for the return ranker
        ret_rank = (
            pd.DataFrame({"d": ts_all.dt.normalize(), "r": y_ret})
            .groupby("d")["r"]
            .rank(pct=True)
            .fillna(0.5)
            .to_numpy(dtype=float)
        )

        splits = list(
            purged_embargoed_date_splits(
                ts_all, n_splits=n_splits, purge_days=fwd_bars, embargo_days=eff_embargo
            )
        )
        if not splits:
            return {"horizon": h_val, "status": "SKIPPED_INSUFFICIENT_DATES", "promoted": False}

        n = len(X_all)
        y_t1_np = y_t1.to_numpy(dtype=int)
        factories = self._clf_factories()
        per_model_oof: Dict[str, np.ndarray] = {k: np.full(n, 0.5) for k in factories}
        oof_mask = np.zeros(n, dtype=bool)
        ranker_oof = np.full(n, 0.5)

        for tr_idx, val_idx in splits:
            if len(np.unique(y_t1_np[tr_idx])) < 2:
                continue
            oof_mask[val_idx] = True
            X_tr, X_val = X_all.iloc[tr_idx], X_all.iloc[val_idx]
            y_tr = y_t1_np[tr_idx]
            for name, fac in factories.items():
                mod = fac()
                mod.fit(X_tr, y_tr)
                per_model_oof[name][val_idx] = mod.predict_proba(X_val)[:, 1]
            rk = self._ranker_factory()
            rk.fit(X_tr, ret_rank[tr_idx])
            ranker_oof[val_idx] = np.clip(rk.predict(X_val), 0.0, 1.0)

        if int(oof_mask.sum()) < 30 or len(np.unique(y_t1_np[oof_mask])) < 2:
            return {"horizon": h_val, "status": "SKIPPED_INVALID_OOF", "promoted": False}

        # Weight ensemble members by OOF ROC-AUC skill
        raw_w: Dict[str, float] = {}
        for name, probs in per_model_oof.items():
            auc_m = float(roc_auc_score(y_t1_np[oof_mask], probs[oof_mask]))
            raw_w[name] = max(0.05, auc_m - 0.45)
        w_sum = sum(raw_w.values()) or 1.0
        norm_w = {k: v / w_sum for k, v in raw_w.items()}

        ens_oof = np.clip(sum(per_model_oof[k] * norm_w[k] for k in factories), 0.01, 0.99)
        cal_res = calibrate_oof_probabilities(ens_oof, y_t1_np, oof_mask, float(ens_oof[oof_mask].mean()))
        regime_series = X_all["regime_code"] if "regime_code" in X_all.columns else pd.Series(0.0, index=X_all.index)
        regime_calibrators = fit_regime_calibrators(ens_oof, y_t1_np, oof_mask, regime_series)
        global_calibrator = (
            {"calibrator": cal_res["calibrator"], "method": str(cal_res["method"])}
            if cal_res.get("is_calibrated") and cal_res.get("calibrator") is not None
            else None
        )
        oof_auc = round(float(roc_auc_score(y_t1_np[oof_mask], ens_oof[oof_mask])), 4)
        oof_acc = round(float(accuracy_score(y_t1_np[oof_mask], (ens_oof[oof_mask] >= 0.5).astype(int))), 4)
        oof_brier = round(float(cal_res["brier_after"]), 4)
        oof_ece = round(float(cal_res["ece"]), 4)

        rank_metrics = compute_walk_forward_rank_metrics(ts_all, ranker_oof, y_ret.to_numpy(dtype=float), mask=oof_mask)

        # Fit final production models on all rows
        final_models = {}
        for name, fac in factories.items():
            m = fac()
            m.fit(X_all, y_t1_np)
            final_models[name] = m
        final_ranker = self._ranker_factory()
        final_ranker.fit(X_all, ret_rank)

        # Fit P10 / P50 / P90 quantile regressors for forward return uncertainty intervals
        y_ret_np = y_ret.to_numpy(dtype=float)
        quantile_models = {}
        for q_name, alpha in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90)):
            q_mod = LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=140,
                learning_rate=0.04,
                max_depth=4,
                num_leaves=15,
                min_child_samples=80,
                subsample=0.80,
                colsample_bytree=0.70,
                random_state=42,
                n_jobs=2,
                verbose=-1,
            )
            q_mod.fit(X_all, y_ret_np)
            quantile_models[q_name] = q_mod

        ref_imps = getattr(final_models["lightgbm"], "feature_importances_", np.zeros(len(CLEAN_FEATURE_COLUMNS)))
        ranked_imps = sorted(zip(CLEAN_FEATURE_COLUMNS, ref_imps), key=lambda x: abs(float(x[1])), reverse=True)[:12]
        feat_imp = {k: round(float(v), 4) for k, v in ranked_imps}

        regime_cal_summary = {
            b: {k: v for k, v in info.items() if k != "calibrator"}
            for b, info in regime_calibrators.items()
        }
        metrics = {
            "samples": int(n),
            "oof_samples": int(oof_mask.sum()),
            "symbols_count": len(symbols_used),
            "validation_accuracy": oof_acc,
            "validation_roc_auc": oof_auc,
            "brier_score": oof_brier,
            "expected_calibration_error": oof_ece,
            "calibration_method": str(cal_res["method"]),
            "positive_rate": round(float(y_t1_np.mean()), 4),
            "regime_calibration": regime_cal_summary,
            **rank_metrics,
        }
        prod_ready = bool(oof_auc >= min_oof_auc and oof_brier <= 0.26)

        bundle = {
            "models": final_models,
            "t1_clf": final_models["lightgbm"],
            "ranker": final_ranker,
            "quantile_models": quantile_models,
            "regime_calibrators": regime_calibrators,
            "global_calibrator": global_calibrator,
            "weights": norm_w,
            "feature_columns": CLEAN_FEATURE_COLUMNS,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "target_type": "triple_barrier_t1",
            "ret_dist_baseline": {
                "mean_pct": round(float(y_ret.mean()), 3),
                "p10_pct": round(float(np.percentile(y_ret, 10)), 3),
                "p50_pct": round(float(np.percentile(y_ret, 50)), 3),
                "p90_pct": round(float(np.percentile(y_ret, 90)), 3),
                "std_pct": round(float(y_ret.std(ddof=1)), 3),
            },
            "metrics": metrics,
            "positive_rate": metrics["positive_rate"],
            "production_ready": prod_ready,
        }

        saved_meta = self.model_manager.save_and_track(
            symbol=POOLED_SYMBOL,
            horizon=h_val,
            model_bundle=bundle,
            metrics=metrics,
            feature_importance=feat_imp,
            baseline_features=X_all,
            params={
                "model_scope": "pooled_cross_sectional",
                "horizon": h_val,
                "universe": universe,
                "symbols_count": len(symbols_used),
                "purge_days": fwd_bars,
                "embargo_days": eff_embargo,
                "n_splits": n_splits,
            },
            production_ready=prod_ready,
            auto_promote_if_empty=force_promote,
        )
        ver = saved_meta["version"]
        if force_promote and not prod_ready:
            self.model_manager.promote_version(
                POOLED_SYMBOL,
                h_val,
                ver,
                reason="Force-promoted pooled cross-sectional bundle",
            )
        return {
            "horizon": h_val,
            "version": ver,
            "promoted": bool(prod_ready or force_promote),
            "production_ready": prod_ready,
            "metrics": metrics,
            "feature_importance": feat_imp,
        }
