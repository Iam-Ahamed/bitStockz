"""Durable DB-backed Prediction Store & Mature Cost-Adjusted Labeling Pipeline.

Every scored opportunity—including IDEA, WAIT, and unavailable-model rows—is persisted
idempotently into ``mlops_predictions``. Market-prediction outcomes are labeled strictly
after the full prediction horizon elapses using later completed bars and Indian
statutory/friction costs, and are kept separate from paper-trade execution fills/P&L.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, time as dt_time, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.logging import get_logger
from app.engines.backtesting.costs import ExecutionCostCalculator
from app.models.persistence import MLOpsPredictionRecord

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")

HORIZON_BAR_LAG: Dict[str, int] = {
    "scalping": 3,
    "intraday": 4,
    "short_term": 5,
    "swing": 15,
}

HORIZON_TIMEFRAME: Dict[str, str] = {
    "scalping": "5m",
    "intraday": "15m",
    "short_term": "1d",
    "swing": "1d",
}


def make_idempotency_key(
    exchange: str,
    symbol: str,
    horizon: str,
    bar_timestamp_iso: str,
    model_version: str = "unavailable",
) -> str:
    """Build a deterministic idempotency key for a scored bar/horizon/model tuple."""
    raw = (
        f"{exchange.upper().strip()}:{symbol.upper().strip()}:{horizon.lower().strip()}:"
        f"{str(bar_timestamp_iso).strip()}:{str(model_version or 'unavailable').strip()}"
    )
    if len(raw) <= 175:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"{exchange.upper()}:{symbol.upper()}:{horizon.lower()}:{digest}"


def compute_feature_ref(feature_snapshot: Optional[Dict[str, Any]]) -> Optional[str]:
    """Compute a reproducible SHA-256 fingerprint for a feature snapshot."""
    if not feature_snapshot:
        return None
    canonical = json.dumps(feature_snapshot, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_bar_timestamp(ts_val: Any) -> datetime:
    """Parse a bar timestamp string/object into a timezone-aware UTC datetime."""
    if isinstance(ts_val, datetime):
        dt = ts_val
    else:
        dt = pd.Timestamp(str(ts_val)).to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(timezone.utc)


def _is_bar_completed(bar_ts: pd.Timestamp, timeframe: str, now_utc: datetime) -> bool:
    """Return False if ``bar_ts`` belongs to an incomplete (still-forming) market bar."""
    ts_utc = bar_ts.tz_localize(IST).tz_convert("UTC") if bar_ts.tzinfo is None else bar_ts.tz_convert("UTC")
    tf = (timeframe or "1d").lower()
    if tf in ("1d", "1wk", "1mo"):
        bar_ist_date = ts_utc.tz_convert(IST).date()
        now_ist = now_utc.astimezone(IST)
        # Daily bar is complete only after 15:35 IST on its trading date (or any prior date).
        if bar_ist_date < now_ist.date():
            return True
        if bar_ist_date > now_ist.date():
            return False
        return now_ist.time() >= dt_time(15, 35)
    # Intraday bar: require bar duration to have elapsed before considering it closed.
    mins = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60}.get(tf, 15)
    return (now_utc - ts_utc.to_pydatetime()).total_seconds() >= mins * 60


def filter_completed_future_bars(
    df: pd.DataFrame,
    pred_bar_ts_utc: datetime,
    timeframe: str,
    now_utc: datetime,
) -> pd.DataFrame:
    """Return only completed bars strictly AFTER ``pred_bar_ts_utc`` (no leakage, no forming bars)."""
    if df is None or df.empty:
        return pd.DataFrame()
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        try:
            idx = pd.to_datetime(idx)
        except Exception:
            return pd.DataFrame()
    idx_utc = idx.tz_localize(IST).tz_convert("UTC") if idx.tz is None else idx.tz_convert("UTC")
    pred_ts = pd.Timestamp(pred_bar_ts_utc)
    if pred_ts.tzinfo is None:
        pred_ts = pred_ts.tz_localize("UTC")
    else:
        pred_ts = pred_ts.tz_convert("UTC")

    future_mask = idx_utc > pred_ts
    if not bool(future_mask.any()):
        return df.iloc[0:0]
    future_df = df.loc[future_mask].copy()
    future_idx_utc = idx_utc[future_mask]
    completed_mask = [_is_bar_completed(ts, timeframe, now_utc) for ts in future_idx_utc]
    future_df = future_df.loc[completed_mask].copy()
    # Sort chronologically and drop duplicate timestamps deterministically
    future_df = future_df[~future_df.index.duplicated(keep="last")].sort_index()
    return future_df


def estimate_roundtrip_cost_bps(
    horizon: str,
    entry_price: float,
    avg_bar_turnover_inr: float = 50_000_000.0,
    cost_calc: Optional[ExecutionCostCalculator] = None,
) -> float:
    """Estimate Indian statutory + spread + slippage round-trip cost in basis points."""
    calc = cost_calc or ExecutionCostCalculator()
    mode = "INTRADAY" if horizon in ("scalping", "intraday") else "DELIVERY"
    # Representative ₹50,000 position notional for standardized prediction labeling
    notional_inr = max(50_000.0, float(entry_price))
    return float(calc.estimate_round_trip_cost_bps(notional_inr=notional_inr, avg_bar_turnover_inr=avg_bar_turnover_inr, mode=mode))


def evaluate_triple_barrier_outcome(
    after_df: pd.DataFrame,
    entry_price: float,
    horizon: str,
    horizon_bars: int,
    direction: str = "LONG",
    stop_loss: Optional[float] = None,
    target_1: Optional[float] = None,
    cost_calc: Optional[ExecutionCostCalculator] = None,
) -> Optional[Dict[str, Any]]:
    """Label a prediction strictly after ``horizon_bars`` completed future bars exist.

    Uses conservative target/stop/time-exit ordering (stop-loss checked before target if
    both touch in the same bar). Returns ``None`` if the full horizon has not matured.
    """
    if entry_price <= 0 or after_df is None or len(after_df) < horizon_bars:
        return None

    window = after_df.iloc[:horizon_bars]
    is_short = direction.upper() in ("SELL", "SHORT", "DOWN")
    exit_price: Optional[float] = None
    exit_reason = "TIME_EXIT"
    exit_bar_ts = window.index[-1]

    for bar_ts, bar in window.iterrows():
        hi = float(bar["high"])
        lo = float(bar["low"])
        if not is_short:
            if stop_loss is not None and stop_loss > 0 and lo <= float(stop_loss):
                exit_price = float(stop_loss)
                exit_reason = "STOP_LOSS"
                exit_bar_ts = bar_ts
                break
            if target_1 is not None and target_1 > 0 and hi >= float(target_1):
                exit_price = float(target_1)
                exit_reason = "TARGET_HIT"
                exit_bar_ts = bar_ts
                break
        else:
            if stop_loss is not None and stop_loss > 0 and hi >= float(stop_loss):
                exit_price = float(stop_loss)
                exit_reason = "STOP_LOSS"
                exit_bar_ts = bar_ts
                break
            if target_1 is not None and target_1 > 0 and lo <= float(target_1):
                exit_price = float(target_1)
                exit_reason = "TARGET_HIT"
                exit_bar_ts = bar_ts
                break

    if exit_price is None:
        exit_price = float(window.iloc[-1]["close"])
        exit_reason = "TIME_EXIT"
        exit_bar_ts = window.index[-1]

    raw_ret_pct = ((exit_price / entry_price) - 1.0) * 100.0
    gross_ret_pct = -raw_ret_pct if is_short else raw_ret_pct
    cost_bps = estimate_roundtrip_cost_bps(horizon=horizon, entry_price=entry_price, cost_calc=cost_calc)
    cost_pct = cost_bps / 100.0
    net_ret_pct = gross_ret_pct - cost_pct

    return {
        "outcome_status": exit_reason,
        "exit_reason": exit_reason,
        "exit_price": round(float(exit_price), 4),
        "exit_bar_timestamp": parse_bar_timestamp(exit_bar_ts),
        "gross_return_pct": round(float(gross_ret_pct), 4),
        "cost_bps": round(float(cost_bps), 2),
        "net_return_pct": round(float(net_ret_pct), 4),
        "actual_return_pct": round(float(net_ret_pct), 4),
        # Directional binary label for calibration metrics: did price move up over the horizon?
        "actual_up": 1 if raw_ret_pct > 0 else 0,
        "net_expectancy_label": 1 if net_ret_pct > 0 else 0,
    }


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 5) -> Optional[float]:
    if len(y_true) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(bins):
        mask = (y_prob >= edges[idx]) & (y_prob <= edges[idx + 1] if idx == bins - 1 else y_prob < edges[idx + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def _summarize_group(rows: List[MLOpsPredictionRecord]) -> Dict[str, Any]:
    total = len(rows)
    mature = [r for r in rows if r.status == "MATURE" and r.net_return_pct is not None]
    n_mature = len(mature)
    scored = [r for r in mature if r.predicted_prob is not None and r.actual_up is not None]

    if n_mature == 0:
        return {
            "total": total,
            "mature": 0,
            "pending": sum(1 for r in rows if r.status == "PENDING_HORIZON"),
            "win_rate_pct": None,
            "avg_gross_return_pct": None,
            "avg_net_return_pct": None,
            "avg_cost_bps": None,
            "brier_score": None,
            "ece": None,
        }

    net_rets = np.asarray([float(r.net_return_pct) for r in mature], dtype=float)
    gross_rets = np.asarray([float(r.gross_return_pct or r.net_return_pct) for r in mature], dtype=float)
    costs = np.asarray([float(r.cost_bps or 0.0) for r in mature], dtype=float)
    win_rate = float(np.mean(net_rets > 0) * 100.0)

    brier: Optional[float] = None
    ece: Optional[float] = None
    if scored:
        yt = np.asarray([int(r.actual_up) for r in scored], dtype=float)
        yp = np.clip(np.asarray([float(r.predicted_prob) for r in scored], dtype=float), 0.001, 0.999)
        brier = round(float(np.mean((yp - yt) ** 2)), 4)
        ece = _compute_ece(yt, yp)

    return {
        "total": total,
        "mature": n_mature,
        "pending": sum(1 for r in rows if r.status == "PENDING_HORIZON"),
        "win_rate_pct": round(win_rate, 2),
        "avg_gross_return_pct": round(float(np.mean(gross_rets)), 4),
        "avg_net_return_pct": round(float(np.mean(net_rets)), 4),
        "avg_cost_bps": round(float(np.mean(costs)), 2),
        "brier_score": brier,
        "ece": ece,
    }


class MLOpsPredictionStore:
    """Thread-safe durable SQLAlchemy repository for predictions and mature labels."""

    def __init__(self, database_url: Optional[str] = None, auto_create_schema: bool = False) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.MLOPS_LABEL_DATABASE_URL or settings.DATABASE_SYNC_URL
        self._engine: Optional[Engine] = None
        self._session_factory: Optional[sessionmaker[Session]] = None
        self._auto_create_schema = auto_create_schema
        self._errors: List[Dict[str, str]] = []
        self._cost_calc = ExecutionCostCalculator()

    def _record_error(self, op: str, exc: Exception) -> None:
        entry = {
            "at": datetime.now(timezone.utc).isoformat(),
            "operation": op,
            "error": f"{type(exc).__name__}: {exc}",
        }
        self._errors.insert(0, entry)
        self._errors = self._errors[:25]
        logger.error("mlops_prediction_store_error", operation=op, error=entry["error"])

    def get_errors(self) -> List[Dict[str, str]]:
        return list(self._errors)

    def _ensure_session_factory(self) -> sessionmaker[Session]:
        if self._session_factory is None:
            kwargs: Dict[str, Any] = {"pool_pre_ping": True}
            if self.database_url.startswith("sqlite"):
                kwargs = {"connect_args": {"check_same_thread": False}}
            self._engine = create_engine(self.database_url, **kwargs)
            if self._auto_create_schema:
                MLOpsPredictionRecord.__table__.create(bind=self._engine, checkfirst=True)
            self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False, autoflush=False)
        return self._session_factory

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None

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
        feature_ref: Optional[str] = None,
        stop_loss: Optional[float] = None,
        target_1: Optional[float] = None,
        target_2: Optional[float] = None,
        paper_trade_id: Optional[str] = None,
        error_detail: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Persist a scored opportunity idempotently.

        Returns ``(record_dict, created)``. If DB persistence fails, the error is logged
        and recorded in ``get_errors()`` instead of being silently swallowed.
        """
        sym = symbol.upper().strip()
        exch = (exchange or "NSE").upper().strip()
        hor = (horizon or "short_term").lower().strip()
        tf = timeframe or HORIZON_TIMEFRAME.get(hor, "1d")
        m_ver = str(model_version or "unavailable")
        m_scope = str(model_scope or "unavailable")
        idem_key = make_idempotency_key(exch, sym, hor, bar_timestamp_iso, m_ver)

        try:
            bar_dt = parse_bar_timestamp(bar_timestamp_iso)
        except Exception as exc:
            self._record_error("parse_bar_timestamp", exc)
            bar_dt = datetime.now(timezone.utc)

        if bullish_prob is None:
            pred_dir = "UNAVAILABLE"
            prob_val: Optional[float] = None
        else:
            prob_val = round(float(bullish_prob), 4)
            pred_dir = "UP" if prob_val >= 0.5 else "DOWN"

        feat_snap = None
        if feature_snapshot:
            feat_snap = {
                str(k): (round(float(v), 6) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                for k, v in feature_snapshot.items()
            }
        eff_feat_ref = feature_ref or compute_feature_ref(feat_snap)
        now_utc = datetime.now(timezone.utc)

        try:
            sf = self._ensure_session_factory()
            with sf() as db:
                existing = db.execute(
                    select(MLOpsPredictionRecord).where(MLOpsPredictionRecord.idempotency_key == idem_key)
                ).scalar_one_or_none()
                if existing is not None:
                    return self._to_dict(existing), False

                rec = MLOpsPredictionRecord(
                    prediction_id=f"PRD-{uuid.uuid4().hex[:12].upper()}",
                    idempotency_key=idem_key,
                    symbol=sym,
                    exchange=exch,
                    sector=sector,
                    horizon=hor,
                    timeframe=tf,
                    bar_timestamp=bar_dt,
                    model_version=m_ver,
                    model_scope=m_scope,
                    predicted_direction=pred_dir,
                    predicted_prob=prob_val,
                    base_rate=round(float(base_rate), 4) if base_rate is not None else None,
                    entry_price=round(float(entry_price), 4),
                    stop_loss=round(float(stop_loss), 4) if stop_loss is not None else None,
                    target_1=round(float(target_1), 4) if target_1 is not None else None,
                    target_2=round(float(target_2), 4) if target_2 is not None else None,
                    regime=str(regime or "UNKNOWN"),
                    decision_tier=str(decision_tier) if decision_tier is not None else None,
                    action=str(action) if action is not None else None,
                    strategy_name=str(strategy_name or "ML_ENSEMBLE")[:80],
                    model_agreement=round(float(model_agreement), 4) if model_agreement is not None else None,
                    gate_results=dict(gate_results or {}),
                    feature_snapshot=feat_snap,
                    feature_ref=eff_feat_ref,
                    horizon_bars=HORIZON_BAR_LAG.get(hor, 5),
                    status="PENDING_HORIZON",
                    outcome_status="PENDING",
                    paper_trade_id=paper_trade_id,
                    error_detail=error_detail,
                    predicted_at=now_utc,
                )
                db.add(rec)
                try:
                    db.commit()
                    db.refresh(rec)
                    return self._to_dict(rec), True
                except IntegrityError:
                    db.rollback()
                    existing = db.execute(
                        select(MLOpsPredictionRecord).where(MLOpsPredictionRecord.idempotency_key == idem_key)
                    ).scalar_one_or_none()
                    return (self._to_dict(existing), False) if existing is not None else (None, False)
        except Exception as exc:
            self._record_error("record_opportunity", exc)
            return None, False

    def label_mature_predictions(
        self,
        *,
        data_fetcher: Optional[Callable[[str, str], Optional[pd.DataFrame]]] = None,
        df_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
        now_utc: Optional[datetime] = None,
        limit: int = 1000,
    ) -> Dict[str, Any]:
        """Label PENDING_HORIZON records whose full horizon has completed."""
        eff_now = now_utc or datetime.now(timezone.utc)
        newly_labeled = 0
        pending = 0
        skipped_no_data = 0
        errors = 0

        try:
            sf = self._ensure_session_factory()
            with sf() as db:
                rows = (
                    db.execute(
                        select(MLOpsPredictionRecord)
                        .where(MLOpsPredictionRecord.status == "PENDING_HORIZON")
                        .order_by(MLOpsPredictionRecord.bar_timestamp.asc())
                        .limit(limit)
                    )
                    .scalars()
                    .all()
                )
                cache: Dict[Tuple[str, str], Optional[pd.DataFrame]] = {}
                for rec in rows:
                    key = (rec.symbol, rec.timeframe)
                    df = None
                    if df_by_symbol and rec.symbol in df_by_symbol:
                        df = df_by_symbol[rec.symbol]
                    elif key in cache:
                        df = cache[key]
                    elif data_fetcher is not None:
                        try:
                            df = data_fetcher(rec.symbol, rec.timeframe)
                            cache[key] = df
                        except Exception as exc:
                            errors += 1
                            rec.error_detail = f"label_fetch_error: {type(exc).__name__}: {exc}"
                            self._record_error(f"label_fetch:{rec.symbol}", exc)
                            continue

                    if df is None or df.empty:
                        skipped_no_data += 1
                        pending += 1
                        continue

                    bar_dt = rec.bar_timestamp or rec.predicted_at
                    if bar_dt.tzinfo is None:
                        bar_dt = bar_dt.replace(tzinfo=timezone.utc)
                    else:
                        bar_dt = bar_dt.astimezone(timezone.utc)

                    after_df = filter_completed_future_bars(df, bar_dt, rec.timeframe, eff_now)
                    direction = "SELL" if (rec.action or "").upper() == "SELL" else (
                        "DOWN" if rec.predicted_direction == "DOWN" else "LONG"
                    )
                    outcome = evaluate_triple_barrier_outcome(
                        after_df=after_df,
                        entry_price=float(rec.entry_price),
                        horizon=rec.horizon,
                        horizon_bars=int(rec.horizon_bars or HORIZON_BAR_LAG.get(rec.horizon, 5)),
                        direction=direction,
                        stop_loss=rec.stop_loss,
                        target_1=rec.target_1,
                        cost_calc=self._cost_calc,
                    )
                    if outcome is None:
                        pending += 1
                        continue

                    rec.status = "MATURE"
                    rec.outcome_status = outcome["outcome_status"]
                    rec.exit_reason = outcome["exit_reason"]
                    rec.exit_price = outcome["exit_price"]
                    rec.exit_bar_timestamp = outcome["exit_bar_timestamp"]
                    rec.gross_return_pct = outcome["gross_return_pct"]
                    rec.cost_bps = outcome["cost_bps"]
                    rec.net_return_pct = outcome["net_return_pct"]
                    rec.actual_return_pct = outcome["actual_return_pct"]
                    rec.actual_up = outcome["actual_up"]
                    rec.net_expectancy_label = outcome["net_expectancy_label"]
                    rec.verified_at = eff_now
                    newly_labeled += 1

                db.commit()
                total_mature = int(
                    db.execute(
                        select(func.count()).select_from(MLOpsPredictionRecord).where(MLOpsPredictionRecord.status == "MATURE")
                    ).scalar()
                    or 0
                )
        except Exception as exc:
            self._record_error("label_mature_predictions", exc)
            return {
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "newly_labeled": newly_labeled,
                "pending_incomplete_horizon": pending,
                "skipped_no_data": skipped_no_data,
                "total_mature": 0,
            }

        return {
            "status": "OK",
            "newly_labeled": newly_labeled,
            "pending_incomplete_horizon": pending,
            "skipped_no_data": skipped_no_data,
            "fetch_errors": errors,
            "total_mature": total_mature,
        }

    def list_predictions(
        self,
        *,
        symbol: Optional[str] = None,
        horizon: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        try:
            sf = self._ensure_session_factory()
            with sf() as db:
                stmt = select(MLOpsPredictionRecord)
                if symbol:
                    stmt = stmt.where(MLOpsPredictionRecord.symbol == symbol.upper())
                if horizon:
                    stmt = stmt.where(MLOpsPredictionRecord.horizon == horizon.lower())
                if status:
                    stmt = stmt.where(MLOpsPredictionRecord.status == status.upper())
                stmt = stmt.order_by(MLOpsPredictionRecord.predicted_at.desc()).limit(limit)
                rows = db.execute(stmt).scalars().all()
                return [self._to_dict(r) for r in rows]
        except Exception as exc:
            self._record_error("list_predictions", exc)
            return []

    def get_coverage_and_breakdowns(self, limit_rows: int = 5000) -> Dict[str, Any]:
        """Compute coverage and stratified performance breakdowns across horizon/sector/regime/symbol."""
        try:
            sf = self._ensure_session_factory()
            with sf() as db:
                rows = (
                    db.execute(
                        select(MLOpsPredictionRecord)
                        .order_by(MLOpsPredictionRecord.predicted_at.desc())
                        .limit(limit_rows)
                    )
                    .scalars()
                    .all()
                )
        except Exception as exc:
            self._record_error("get_coverage_and_breakdowns", exc)
            return {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
                "coverage": {
                    "total_predictions": 0,
                    "unique_symbols": 0,
                    "pending_count": 0,
                    "mature_count": 0,
                    "unavailable_model_count": 0,
                    "idea_or_wait_count": 0,
                    "last_prediction_at": None,
                },
                "by_horizon": {},
                "by_sector": {},
                "by_regime": {},
                "by_symbol": {},
            }

        by_horizon: Dict[str, List[MLOpsPredictionRecord]] = {}
        by_sector: Dict[str, List[MLOpsPredictionRecord]] = {}
        by_regime: Dict[str, List[MLOpsPredictionRecord]] = {}
        by_symbol: Dict[str, List[MLOpsPredictionRecord]] = {}
        unique_syms = set()
        pending = 0
        mature = 0
        unavailable = 0
        idea_wait = 0
        last_pred_at: Optional[datetime] = None

        for r in rows:
            unique_syms.add(r.symbol)
            if r.status == "PENDING_HORIZON":
                pending += 1
            elif r.status == "MATURE":
                mature += 1
            if r.predicted_prob is None:
                unavailable += 1
            if (r.action or "").upper() in ("WAIT", "") or (r.decision_tier or "").upper() in ("IDEA", "WAIT"):
                idea_wait += 1
            if last_pred_at is None or (r.predicted_at and r.predicted_at > last_pred_at):
                last_pred_at = r.predicted_at

            by_horizon.setdefault(r.horizon or "unknown", []).append(r)
            by_sector.setdefault(r.sector or "Unknown", []).append(r)
            by_regime.setdefault(r.regime or "UNKNOWN", []).append(r)
            by_symbol.setdefault(r.symbol, []).append(r)

        top_symbols = dict(sorted(by_symbol.items(), key=lambda kv: len(kv[1]), reverse=True)[:30])
        return {
            "available": True,
            "error": None,
            "coverage": {
                "total_predictions": len(rows),
                "unique_symbols": len(unique_syms),
                "pending_count": pending,
                "mature_count": mature,
                "unavailable_model_count": unavailable,
                "idea_or_wait_count": idea_wait,
                "last_prediction_at": last_pred_at.isoformat() if last_pred_at else None,
            },
            "by_horizon": {k: _summarize_group(v) for k, v in sorted(by_horizon.items())},
            "by_sector": {k: _summarize_group(v) for k, v in sorted(by_sector.items())},
            "by_regime": {k: _summarize_group(v) for k, v in sorted(by_regime.items())},
            "by_symbol": {k: _summarize_group(v) for k, v in top_symbols.items()},
        }

    @staticmethod
    def _to_dict(r: MLOpsPredictionRecord) -> Dict[str, Any]:
        return {
            "prediction_id": r.prediction_id,
            "idempotency_key": r.idempotency_key,
            "symbol": r.symbol,
            "exchange": r.exchange,
            "sector": r.sector,
            "horizon": r.horizon,
            "timeframe": r.timeframe,
            "bar_timestamp_iso": r.bar_timestamp.isoformat() if r.bar_timestamp else None,
            "model_version": r.model_version,
            "model_scope": r.model_scope,
            "predicted_direction": r.predicted_direction,
            "bullish_prob": r.predicted_prob,
            "base_rate": r.base_rate,
            "entry_price": r.entry_price,
            "stop_loss": r.stop_loss,
            "target_1": r.target_1,
            "target_2": r.target_2,
            "regime": r.regime,
            "decision_tier": r.decision_tier,
            "action": r.action,
            "strategy_name": r.strategy_name,
            "model_agreement": r.model_agreement,
            "gate_results": r.gate_results or {},
            "feature_snapshot": r.feature_snapshot,
            "feature_ref": r.feature_ref,
            "horizon_bars": r.horizon_bars,
            "status": r.status,
            "outcome_status": r.outcome_status,
            "verified": r.status == "MATURE",
            "exit_price": r.exit_price,
            "exit_bar_timestamp": r.exit_bar_timestamp.isoformat() if r.exit_bar_timestamp else None,
            "exit_reason": r.exit_reason,
            "gross_return_pct": r.gross_return_pct,
            "cost_bps": r.cost_bps,
            "net_return_pct": r.net_return_pct,
            "actual_return_pct": r.actual_return_pct,
            "actual_direction": ("UP" if r.actual_up == 1 else "DOWN") if r.actual_up is not None else None,
            "net_expectancy_label": r.net_expectancy_label,
            "paper_trade_id": r.paper_trade_id,
            "error_detail": r.error_detail,
            "predicted_at": r.predicted_at.isoformat() if r.predicted_at else None,
            "outcome_recorded_at": r.verified_at.isoformat() if r.verified_at else None,
        }


_SHARED_PREDICTION_STORE: Optional[MLOpsPredictionStore] = None


def get_shared_prediction_store() -> MLOpsPredictionStore:
    global _SHARED_PREDICTION_STORE
    if _SHARED_PREDICTION_STORE is None:
        _SHARED_PREDICTION_STORE = MLOpsPredictionStore()
    return _SHARED_PREDICTION_STORE
