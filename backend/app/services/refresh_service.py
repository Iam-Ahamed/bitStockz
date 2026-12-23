"""Incremental Refresh & Cache Invalidation Service."""

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import and_, or_, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.error_metrics import record_swallowed_error
from app.core.logging import get_logger
from app.core.security import sanitize_external_error
from app.db.redis_client import get_ready_redis_client, mark_redis_unavailable
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar
from app.engines.data_ingestion.providers.base import FreshnessStatus
from app.engines.data_ingestion.resampler import MultiTimeframeResampler
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.models.instrument import Instrument
from app.models.market_data import (
    IngestionWatermark,
    OHLCVBar,
    dedup_ohlcv_rows,
    normalize_ohlcv_timestamp,
)
from app.schemas.market_data import RefreshResponse, RefreshSymbolResult

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")


@dataclass
class RefreshJobState:
    job_id: str
    status: str  # QUEUED | RUNNING | COMPLETED | COMPLETED_WITH_WARNINGS | FAILED
    progress_pct: int = 0
    current_step: str = "Initializing refresh orchestration"
    steps_completed: List[str] = field(default_factory=list)
    started_at: str = ""
    completed_at: Optional[str] = None
    exact_update_timestamp: Optional[str] = None
    providers_available: List[str] = field(default_factory=list)
    ml_recalculated_symbols: List[str] = field(default_factory=list)
    rankings_updated: int = 0
    error: Optional[str] = None
    response: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress_pct": self.progress_pct,
            "current_step": self.current_step,
            "steps_completed": self.steps_completed,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "exact_update_timestamp": self.exact_update_timestamp,
            "providers_available": self.providers_available,
            "ml_recalculated_symbols": self.ml_recalculated_symbols,
            "rankings_updated": self.rankings_updated,
            "error": self.error,
            "response": self.response,
        }


class IncrementalRefreshService:
    """Fetches only delta/missing bars since watermark, resamples MTF, invalidates cache & updates signals."""

    def __init__(self, data_engine: Optional[IndianStockDataEngine] = None) -> None:
        self.data_engine = data_engine or get_shared_data_engine()
        self.resampler = MultiTimeframeResampler()
        self.tech_engine = TechnicalAnalysisEngine()
        self._memory_watermarks: Dict[str, datetime] = {}
        self._jobs: Dict[str, RefreshJobState] = {}
        self.last_successful_refresh_iso: Optional[str] = None
        self.last_failed_error: Optional[str] = None

    async def _get_last_watermark(
        self,
        db: Optional[AsyncSession],
        symbol: str,
        exchange: str,
        timeframe: str,
    ) -> Optional[datetime]:
        mem_key = f"{exchange}:{symbol}:{timeframe}"
        if db is not None:
            try:
                res = await db.execute(
                    select(IngestionWatermark).where(
                        IngestionWatermark.symbol == symbol,
                        IngestionWatermark.exchange == exchange,
                        IngestionWatermark.timeframe == timeframe,
                    )
                )
                wm = res.scalar_one_or_none()
                if wm and wm.last_bar_timestamp:
                    return wm.last_bar_timestamp
            except Exception as exc:
                logger.debug("watermark_db_read_fallback", error=str(exc))
        return self._memory_watermarks.get(mem_key)

    async def _save_watermark(
        self,
        db: Optional[AsyncSession],
        symbol: str,
        exchange: str,
        timeframe: str,
        last_bar_ts: Optional[datetime],
        updated_at: datetime,
        source_provider: str,
        freshness_status: str,
        bars_ingested: int,
        last_error: Optional[str] = None,
    ) -> None:
        mem_key = f"{exchange}:{symbol}:{timeframe}"
        if last_bar_ts:
            self._memory_watermarks[mem_key] = last_bar_ts
            if len(self._memory_watermarks) > 500:
                oldest_key = next(iter(self._memory_watermarks))
                self._memory_watermarks.pop(oldest_key, None)

        if db is None:
            return
        try:
            stmt = (
                pg_insert(IngestionWatermark)
                .values(
                    symbol=symbol,
                    exchange=exchange,
                    timeframe=timeframe,
                    last_bar_timestamp=last_bar_ts,
                    last_successful_update=updated_at if last_error is None else None,
                    source_provider=source_provider,
                    freshness_status=freshness_status,
                    bars_ingested=bars_ingested,
                    last_error=last_error,
                    updated_at=updated_at,
                )
                .on_conflict_do_update(
                    constraint="uq_watermark_sym_exch_tf",
                    set_={
                        "last_bar_timestamp": last_bar_ts,
                        "last_successful_update": updated_at,
                        "source_provider": source_provider,
                        "freshness_status": freshness_status,
                        "bars_ingested": bars_ingested,
                        "last_error": last_error,
                        "updated_at": updated_at,
                    },
                )
            )
            await db.execute(stmt)
            await db.commit()
        except Exception as exc:
            logger.warning("watermark_db_save_skip", error=str(exc))
            await db.rollback()

    async def _invalidate_symbol_caches(self, symbols: List[str]) -> int:
        """Delete stale OHLCV, market overview, analysis, and screener keys from Redis & provider cache."""
        invalidated = self.data_engine.clear_caches(symbols)
        try:
            from app.services.signal_service import get_shared_signal_service
            invalidated += get_shared_signal_service().clear_screener_cache()
        except Exception as exc:
            count = record_swallowed_error("refresh.clear_screener_cache", exc)
            logger.warning(
                "refresh_screener_cache_clear_failed",
                symbols=symbols,
                error=str(exc),
                error_type=type(exc).__name__,
                swallowed_count=count,
            )
        client = await get_ready_redis_client()
        if client is None:
            return invalidated
        try:
            patterns = [f"bitstockz:ohlcv:{s.upper()}:*" for s in symbols]
            patterns.extend([f"bitstockz:analysis:{s.upper()}:*" for s in symbols])
            patterns.extend(["bitstockz:screener:*", "bitstockz:market:overview"])
            keys_to_delete: List[str] = []
            for pat in patterns:
                async for key in client.scan_iter(match=pat):
                    keys_to_delete.append(key)
            if keys_to_delete:
                invalidated += int(await client.delete(*keys_to_delete))
        except Exception as exc:
            mark_redis_unavailable()
            logger.debug("redis_invalidation_skip", error=str(exc))
        return invalidated

    @staticmethod
    async def _resolve_active_db(db: Optional[AsyncSession]) -> Optional[AsyncSession]:
        if db is None:
            return None
        try:
            await asyncio.wait_for(db.execute(text("SELECT 1")), timeout=1.2)
            return db
        except Exception:
            return None

    async def _upsert_bars(
        self,
        db: Optional[AsyncSession],
        symbol: str,
        exchange: str,
        timeframe: str,
        df: pd.DataFrame,
        provider_name: str,
    ) -> int:
        if db is None or df.empty:
            return 0
        try:
            meta = self.data_engine.get_instrument_meta(symbol, exchange)
            inst_res = await db.execute(
                select(Instrument).where(Instrument.yahoo_symbol == meta.yahoo_symbol)
            )
            inst = inst_res.scalar_one_or_none()
            if inst is None:
                inst = Instrument(
                    symbol=meta.symbol,
                    yahoo_symbol=meta.yahoo_symbol,
                    name=meta.name,
                    exchange=meta.exchange,
                    sector=meta.sector,
                    instrument_type=meta.instrument_type,
                    tick_size=meta.tick_size,
                    lot_size=meta.lot_size,
                    index_memberships=list(meta.index_memberships),
                )
                db.add(inst)
                await db.flush()

            enriched = self.tech_engine.compute_dataframe(df)
            is_adjusted_provider = "yfinance" in provider_name.lower()
            rows = []
            for ts, row in enriched.iterrows():
                rows.append(
                    {
                        "instrument_id": inst.id,
                        "timeframe": timeframe,
                        "timestamp": normalize_ohlcv_timestamp(ts, timeframe),
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": int(row["volume"]),
                        "vwap": float(row["vwap"]) if pd.notna(row["vwap"]) else None,
                        "source_provider": provider_name[:32],
                        "is_adjusted": bool(row.get("is_adjusted", is_adjusted_provider)),
                    }
                )

            rows = dedup_ohlcv_rows(rows)
            if rows:
                stmt = pg_insert(OHLCVBar).values(rows)
                existing_is_adjusted = or_(
                    OHLCVBar.is_adjusted.is_(True),
                    OHLCVBar.source_provider.ilike("%yfinance%"),
                )
                incoming_is_adjusted = or_(
                    stmt.excluded.is_adjusted.is_(True),
                    stmt.excluded.source_provider.ilike("%yfinance%"),
                )
                allow_overwrite = or_(
                    existing_is_adjusted,
                    and_(
                        ~incoming_is_adjusted,
                        or_(OHLCVBar.volume <= 0, stmt.excluded.volume >= OHLCVBar.volume),
                    ),
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["instrument_id", "timeframe", "timestamp"],
                    set_={
                        "open": stmt.excluded.open,
                        "high": stmt.excluded.high,
                        "low": stmt.excluded.low,
                        "close": stmt.excluded.close,
                        "volume": stmt.excluded.volume,
                        "vwap": stmt.excluded.vwap,
                        "source_provider": stmt.excluded.source_provider,
                        "is_adjusted": stmt.excluded.is_adjusted,
                    },
                    where=allow_overwrite,
                )
                await db.execute(stmt)
                await db.commit()
                return len(rows)
        except Exception as exc:
            logger.warning("incremental_db_upsert_skip", symbol=symbol, error=str(exc))
            await db.rollback()
        return 0

    async def refresh_incremental(
        self,
        db: Optional[AsyncSession],
        symbols: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
        exchange: str = "NSE",
        recalculate_signals: bool = True,
    ) -> RefreshResponse:
        """Incrementally update only missing/new candles since last watermark."""
        active_db = await self._resolve_active_db(db)
        target_symbols = [s.upper() for s in (symbols or ["NIFTY50", "BANKNIFTY", "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK"])]
        target_tfs = timeframes or ["1d"]
        now_ist = datetime.now(tz=IST)

        results: List[RefreshSymbolResult] = []
        failed_warnings: List[str] = []
        dominant_source = "none"
        dominant_freshness = FreshnessStatus.UNAVAILABLE.value

        for sym in target_symbols:
            for tf in target_tfs:
                last_wm = await self._get_last_watermark(active_db, sym, exchange, tf)
                if last_wm is not None:
                    # Fetch small overlap window to capture revisions to the latest incomplete bar
                    overlap = timedelta(days=3) if tf in ("1d", "1wk") else timedelta(hours=6)
                    start_dt = last_wm.astimezone(IST) - overlap
                else:
                    default_days = 180 if tf in ("1d", "1wk") else 10
                    start_dt = now_ist - timedelta(days=default_days)

                report = await asyncio.to_thread(
                    self.data_engine.fetch_ohlcv,
                    symbol=sym,
                    timeframe=tf,
                    exchange=exchange,
                    start_dt=start_dt,
                    end_dt=now_ist,
                    min_bars=1,
                )
                meta = getattr(report, "fetch_meta", None) or self.data_engine.last_fetch_meta
                provider_name = str(
                    getattr(report, "source_provider", "") or meta.get("provider_name") or "none"
                )
                freshness = str(
                    getattr(report, "freshness_status", "")
                    or meta.get("freshness_status")
                    or FreshnessStatus.UNAVAILABLE.value
                )

                if not report.passed or report.cleaned_df.empty:
                    failed_warnings.extend(report.warnings)
                    await self._save_watermark(
                        active_db, sym, exchange, tf, last_wm, now_ist, provider_name, freshness, 0,
                        last_error="; ".join(report.warnings),
                    )
                    results.append(
                        RefreshSymbolResult(
                            symbol=sym,
                            timeframe=tf,
                            bars_fetched=0,
                            bars_persisted=0,
                            data_source=provider_name,
                            freshness_status=freshness,
                            is_stale=True,
                            data_age_seconds=report.data_age_seconds,
                            warnings=report.warnings,
                        )
                    )
                    continue

                dominant_source = provider_name
                dominant_freshness = freshness
                df = report.cleaned_df
                if last_wm is not None:
                    delta_df = df[df.index >= pd.Timestamp(last_wm.astimezone(IST)) - pd.Timedelta(minutes=1)]
                    if delta_df.empty:
                        delta_df = df.tail(2)
                else:
                    delta_df = df

                persisted = await self._upsert_bars(active_db, sym, exchange, tf, delta_df, provider_name)

                # Resample higher timeframes automatically from validated bars
                resampled_tfs: List[str] = []
                if tf == "1d" and len(df) >= 5:
                    wk_df = self.resampler.resample(df, "1d", "1wk")
                    if not wk_df.empty:
                        await self._upsert_bars(active_db, sym, exchange, "1wk", wk_df.tail(4), provider_name)
                        resampled_tfs.append("1wk")
                elif tf in ("1m", "5m") and len(df) >= 5:
                    for higher_tf in ("5m", "15m", "30m", "1h"):
                        if higher_tf != tf and (tf == "1m" or higher_tf in ("15m", "30m", "1h")):
                            hi_df = self.resampler.resample(df, tf, higher_tf)
                            if not hi_df.empty:
                                await self._upsert_bars(active_db, sym, exchange, higher_tf, hi_df.tail(20), provider_name)
                                resampled_tfs.append(higher_tf)

                latest_bar_ts = normalize_ohlcv_timestamp(df.index[-1], tf)
                await self._save_watermark(
                    active_db, sym, exchange, tf, latest_bar_ts, now_ist, provider_name, freshness, len(delta_df)
                )

                results.append(
                    RefreshSymbolResult(
                        symbol=sym,
                        timeframe=tf,
                        bars_fetched=len(delta_df),
                        bars_persisted=persisted,
                        resampled_timeframes=resampled_tfs,
                        data_source=provider_name,
                        freshness_status=freshness,
                        is_stale=report.is_stale,
                        data_age_seconds=report.data_age_seconds,
                        warnings=report.warnings,
                    )
                )

        invalidated = await self._invalidate_symbol_caches(target_symbols)

        recalculated = 0
        if recalculate_signals:
            from app.schemas.signal import HorizonType
            from app.services.signal_service import get_shared_signal_service

            sig_svc = get_shared_signal_service()
            for sym in target_symbols:
                if sym in ("NIFTY50", "BANKNIFTY", "INDIAVIX"):
                    continue
                try:
                    await sig_svc.analyze_stock(
                        db=active_db,
                        symbol=sym,
                        horizon=HorizonType.SHORT_TERM,
                        exchange=exchange,
                        include_backtest=False,
                        persist_signal=True,
                    )
                    recalculated += 1
                except Exception as exc:
                    failed_warnings.append(f"Signal recalculation skipped for {sym}: {sanitize_external_error(exc)}")

        self.last_successful_refresh_iso = now_ist.isoformat()
        return RefreshResponse(
            last_successful_update=now_ist.isoformat(),
            market_status=NSETradingCalendar.get_session_status(now_ist),
            data_source=dominant_source,
            freshness_status=dominant_freshness,
            cache_keys_invalidated=invalidated,
            signals_recalculated=recalculated,
            failed_provider_warnings=list(dict.fromkeys(failed_warnings)),
            results=results,
        )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self._jobs.get(job_id)
        return job.to_dict() if job else None

    def list_jobs(self, limit: int = 15) -> List[Dict[str, Any]]:
        jobs = sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)
        return [j.to_dict() for j in jobs[:limit]]

    async def orchestrate_refresh(
        self,
        db: Optional[AsyncSession],
        symbols: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
        exchange: str = "NSE",
        recalculate_signals: bool = True,
    ) -> Dict[str, Any]:
        """Execute full 12-step manual refresh pipeline with progress state & incremental ML updates."""
        job_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        now_ist = datetime.now(tz=IST)
        job = RefreshJobState(
            job_id=job_id,
            status="RUNNING",
            progress_pct=5,
            current_step="1. Verifying provider availability",
            started_at=now_ist.isoformat(),
        )
        self._jobs[job_id] = job

        def _mark(pct: int, step_label: str) -> None:
            job.progress_pct = pct
            job.current_step = step_label
            job.steps_completed.append(step_label)

        try:
            active_db = await self._resolve_active_db(db)
            # Step 1: Verify provider availability
            caps = self.data_engine.list_provider_capabilities()
            avail = [c["display_name"] for c in caps if c.get("configured") or "yahoo" in c.get("provider_name", "")]
            job.providers_available = avail
            _mark(15, "1-2. Verified providers & requested latest market data")

            # Steps 3-6: Fetch delta candles, validate, persist DB & invalidate caches
            _mark(30, "3-6. Fetching delta candles, validating & updating database/indicators")
            refresh_resp = await self.refresh_incremental(
                db=active_db,
                symbols=symbols,
                timeframes=timeframes,
                exchange=exchange,
                recalculate_signals=False,  # Handle steps 7-10 explicitly below with telemetry
            )

            # Determine which equities actually have new/updated bars requiring strategy + ML refresh
            target_symbols = [
                s.upper()
                for s in (symbols or ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK"])
                if s.upper() not in ("NIFTY50", "BANKNIFTY", "INDIAVIX")
            ]
            new_bar_syms = {r.symbol.upper() for r in refresh_resp.results if r.bars_fetched > 0}
            eval_syms = ([s for s in target_symbols if s in new_bar_syms] or target_symbols)[:6]

            # Steps 7-10: Re-evaluate affected strategies, selectively recalculate ML, update rankings & signals
            _mark(60, "7-8. Re-evaluating strategies & running incremental ML predictions")
            from app.schemas.signal import HorizonType
            from app.services.signal_service import get_shared_signal_service

            sig_svc = get_shared_signal_service()
            recalculated = 0
            warnings = list(refresh_resp.failed_provider_warnings)
            for sym in eval_syms:
                try:
                    ana = await sig_svc.analyze_stock(
                        db=active_db,
                        symbol=sym,
                        horizon=HorizonType.SHORT_TERM,
                        exchange=exchange,
                        include_backtest=False,
                        persist_signal=True,
                    )
                    recalculated += 1
                    if ana.ml_prediction.get("bullish_probability") is not None:
                        job.ml_recalculated_symbols.append(sym)
                except Exception as exc:
                    warnings.append(f"Refresh evaluation skipped for {sym}: {exc}")

            _mark(85, "9-10. Updating stock rankings & signal states")
            job.rankings_updated = len(sig_svc.duplicate_controller.list_tracked())

            # Step 11-12: Record exact timestamp & emit real-time refresh notification
            exact_ts = datetime.now(tz=IST).isoformat()
            refresh_resp.signals_recalculated = recalculated
            refresh_resp.last_successful_update = exact_ts
            refresh_resp.failed_provider_warnings = list(dict.fromkeys(warnings))
            self.last_successful_refresh_iso = exact_ts

            try:
                from app.api.ws import broadcast_ws_event

                await broadcast_ws_event(
                    {
                        "event": "REFRESH_COMPLETED",
                        "job_id": job_id,
                        "exact_update_timestamp": exact_ts,
                        "signals_recalculated": recalculated,
                        "rankings_updated": job.rankings_updated,
                    }
                )
            except Exception as exc:
                count = record_swallowed_error("refresh.broadcast_ws_event", exc)
                logger.warning(
                    "refresh_ws_broadcast_failed",
                    job_id=job_id,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    swallowed_count=count,
                )

            _mark(100, "11-12. Dashboard synced & exact timestamp recorded")
            job.exact_update_timestamp = exact_ts
            job.completed_at = exact_ts
            job.status = "COMPLETED_WITH_WARNINGS" if warnings else "COMPLETED"
            job.response = refresh_resp.model_dump(mode="json")
            return job.to_dict()
        except Exception as exc:
            safe_err = sanitize_external_error(exc)
            self.last_failed_error = safe_err
            job.status = "FAILED"
            job.error = safe_err
            job.completed_at = datetime.now(tz=IST).isoformat()
            return job.to_dict()


_SHARED_REFRESH_SERVICE: Optional[IncrementalRefreshService] = None


def get_shared_refresh_service() -> IncrementalRefreshService:
    global _SHARED_REFRESH_SERVICE
    if _SHARED_REFRESH_SERVICE is None:
        _SHARED_REFRESH_SERVICE = IncrementalRefreshService()
    return _SHARED_REFRESH_SERVICE
