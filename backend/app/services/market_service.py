"""Orchestration service connecting Indian Stock Data Engine, Postgres, Redis & Market Intelligence."""

import asyncio
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.error_metrics import record_swallowed_error
from app.core.logging import get_logger
from app.db.redis_client import get_ready_redis_client, mark_redis_unavailable
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.engines.data_ingestion.providers.base import FreshnessStatus
from app.engines.data_ingestion.universe import DEFAULT_INDIAN_UNIVERSE
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.market_intelligence.india_datasets import build_india_datasets_status
from app.engines.market_intelligence.intelligence import MarketIntelligenceEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.models.feature import MarketRegimeSnapshot
from app.models.instrument import Instrument
from app.models.market_data import (
    IndiaMarketIntelRecord,
    OHLCVBar,
    dedup_ohlcv_rows,
    normalize_ohlcv_timestamp,
)
from app.schemas.market_data import (
    BenchmarkPulse,
    CandleOut,
    DataQualityOut,
    IndiaDatasetStatusOut,
    InstrumentOut,
    MarketOverviewResponse,
    OHLCVResponse,
    SectorPerformanceOut,
)

logger = get_logger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class MarketService:
    """Coordinates market data ingestion, caching, persistence, and India intelligence."""

    def __init__(self, data_engine: Optional[IndianStockDataEngine] = None) -> None:
        self.settings = get_settings()
        self.data_engine = data_engine or get_shared_data_engine()
        self.tech_engine = TechnicalAnalysisEngine()
        self.intel_engine = MarketIntelligenceEngine()
        self.ict_engine = ICTStrategyEngine()
        self._overview_cache: Optional[tuple[float, MarketOverviewResponse]] = None
        self._bhav_quotes_cache: Optional[tuple[float, Dict[str, Dict[str, object]]]] = None
        self._universe_seeded: bool = False

    async def seed_universe(self, db: AsyncSession, force: bool = False) -> List[Instrument]:
        """Ensure core NSE/BSE equities and indices exist in PostgreSQL using chunked bulk upserts."""
        if not self._universe_seeded or force:
            rows = [
                {
                    "symbol": item.symbol,
                    "yahoo_symbol": item.yahoo_symbol,
                    "name": item.name,
                    "exchange": item.exchange,
                    "sector": item.sector,
                    "instrument_type": item.instrument_type,
                    "isin": item.isin,
                    "bse_code": item.bse_code,
                    "series": item.series,
                    "lot_size": item.lot_size,
                    "tick_size": item.tick_size,
                    "kite_token": item.kite_token,
                    "upstox_instrument_key": item.upstox_instrument_key,
                    "angel_token": item.angel_token,
                    "dhan_security_id": item.dhan_security_id,
                    "index_memberships": list(item.index_memberships),
                    "surveillance_tier": item.surveillance_tier,
                    "fno_ban_active": item.fno_ban_active,
                    "circuit_limit_pct": item.circuit_limit_pct,
                    "is_active": True,
                }
                for item in self.data_engine.list_universe()
            ]
            # Chunk into batches of 400 to stay safely under asyncpg's 32,767 bind-parameter limit
            chunk_size = 400
            for start in range(0, len(rows), chunk_size):
                chunk = rows[start : start + chunk_size]
                stmt = pg_insert(Instrument).values(chunk).on_conflict_do_nothing(index_elements=["yahoo_symbol"])
                await db.execute(stmt)
            if rows:
                await db.commit()
            self._universe_seeded = True
        res = await db.execute(select(Instrument).where(Instrument.is_active.is_(True)).order_by(Instrument.id))
        return list(res.scalars().all())

    async def get_ohlcv_with_indicators(
        self,
        db: Optional[AsyncSession],
        symbol: str,
        timeframe: str = "1d",
        exchange: str = "NSE",
        limit: int = 200,
    ) -> tuple[OHLCVResponse, pd.DataFrame]:
        """Fetch validated OHLCV data, enrich with indicators, attach quality & provenance."""
        cache_key = f"bitstockz:ohlcv:{symbol.upper()}:{exchange.upper()}:{timeframe}"
        report = await asyncio.to_thread(
            self.data_engine.fetch_ohlcv, symbol=symbol, timeframe=timeframe, exchange=exchange
        )
        meta = self.data_engine.last_fetch_meta
        provider_name = str(meta.get("provider_name", "none"))
        freshness_status = str(meta.get("freshness_status", FreshnessStatus.UNAVAILABLE.value))
        now_iso = datetime.now(tz=IST).isoformat()

        quality_out = DataQualityOut(
            validation_passed=report.passed,
            is_stale=report.is_stale,
            stale_reason=report.stale_reason,
            data_age_seconds=report.data_age_seconds,
            allow_signal_generation=report.allow_signal_generation,
            dropped_rows=report.dropped_rows,
            duplicate_rows_removed=report.duplicate_rows_removed,
            missing_candles_estimated=report.missing_candles_estimated,
            abnormal_volume_bars=report.abnormal_volume_bars,
            warnings=report.warnings,
        )

        if not report.passed or report.cleaned_df.empty:
            return (
                OHLCVResponse(
                    symbol=symbol.upper(),
                    exchange=exchange.upper(),
                    timeframe=timeframe,
                    bars_count=0,
                    data_source=provider_name,
                    freshness_status=FreshnessStatus.UNAVAILABLE.value,
                    last_successful_update=None,
                    validation_passed=False,
                    validation_warnings=report.warnings,
                    quality=quality_out,
                    candles=[],
                ),
                pd.DataFrame(),
            )

        enriched = self.tech_engine.compute_dataframe(report.cleaned_df)
        sliced = enriched.tail(limit)

        candles: List[CandleOut] = []
        for ts, row in sliced.iterrows():
            candles.append(
                CandleOut(
                    time=int(ts.timestamp()),
                    timestamp_iso=ts.isoformat(),
                    open=round(float(row["open"]), 2),
                    high=round(float(row["high"]), 2),
                    low=round(float(row["low"]), 2),
                    close=round(float(row["close"]), 2),
                    volume=int(row["volume"]),
                    ema_9=round(float(row["ema_9"]), 2) if pd.notna(row["ema_9"]) else None,
                    ema_21=round(float(row["ema_21"]), 2) if pd.notna(row["ema_21"]) else None,
                    ema_50=round(float(row["ema_50"]), 2) if pd.notna(row["ema_50"]) else None,
                    vwap=round(float(row["vwap"]), 2) if pd.notna(row["vwap"]) else None,
                    rsi_14=round(float(row["rsi_14"]), 2) if "rsi_14" in row and pd.notna(row["rsi_14"]) else None,
                    macd=round(float(row["macd"]), 4) if "macd" in row and pd.notna(row["macd"]) else None,
                    macd_signal=round(float(row["macd_signal"]), 4) if "macd_signal" in row and pd.notna(row["macd_signal"]) else None,
                    macd_hist=round(float(row["macd_hist"]), 4) if "macd_hist" in row and pd.notna(row["macd_hist"]) else None,
                    adx_14=round(float(row["adx_14"]), 2) if "adx_14" in row and pd.notna(row["adx_14"]) else None,
                    atr_14=round(float(row["atr_14"]), 2) if "atr_14" in row and pd.notna(row["atr_14"]) else None,
                    delivery_pct=round(float(row["delivery_pct"]), 2)
                    if "delivery_pct" in row and pd.notna(row["delivery_pct"])
                    else None,
                    open_interest=int(row["open_interest"])
                    if "open_interest" in row and pd.notna(row["open_interest"])
                    else None,
                )
            )

        redis_client = await get_ready_redis_client()
        if redis_client is not None and candles:
            try:
                latest_c = candles[-1]
                prev_c = candles[-2] if len(candles) >= 2 else latest_c
                chg = ((latest_c.close / prev_c.close) - 1.0) * 100.0 if prev_c.close else 0.0
                await redis_client.setex(
                    cache_key,
                    120,
                    json.dumps(
                        {
                            "last_price": latest_c.close,
                            "change_pct": round(chg, 2),
                            "volume": latest_c.volume,
                            "freshness_status": freshness_status,
                        }
                    ),
                )
            except Exception as exc:
                mark_redis_unavailable()
                logger.debug("redis_cache_skip", error=str(exc))

        if db is not None:
            try:
                await self._persist_bars(db, symbol, exchange, timeframe, sliced, provider_name)
            except Exception as exc:
                logger.warning("db_ohlcv_persist_failed", symbol=symbol, error=str(exc))

        response = OHLCVResponse(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            timeframe=timeframe,
            bars_count=len(candles),
            data_source=provider_name,
            freshness_status=freshness_status,
            last_successful_update=now_iso,
            validation_passed=True,
            validation_warnings=report.warnings,
            quality=quality_out,
            candles=candles,
        )
        return response, enriched

    async def _persist_bars(
        self,
        db: AsyncSession,
        symbol: str,
        exchange: str,
        timeframe: str,
        df: pd.DataFrame,
        provider_name: str,
    ) -> None:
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
                isin=meta.isin,
                bse_code=meta.bse_code,
                kite_token=meta.kite_token,
                upstox_instrument_key=meta.upstox_instrument_key,
                angel_token=meta.angel_token,
                dhan_security_id=meta.dhan_security_id,
                tick_size=meta.tick_size,
                lot_size=meta.lot_size,
                index_memberships=list(meta.index_memberships),
                surveillance_tier=meta.surveillance_tier,
                fno_ban_active=meta.fno_ban_active,
                circuit_limit_pct=meta.circuit_limit_pct,
            )
            db.add(inst)
            await db.flush()

        rows = []
        for ts, row in df.tail(100).iterrows():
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
                    "delivery_qty": int(row["delivery_qty"]) if "delivery_qty" in row and pd.notna(row["delivery_qty"]) else None,
                    "delivery_pct": float(row["delivery_pct"]) if "delivery_pct" in row and pd.notna(row["delivery_pct"]) else None,
                    "traded_value": float(row["traded_value"]) if "traded_value" in row and pd.notna(row["traded_value"]) else None,
                    "open_interest": int(row["open_interest"]) if "open_interest" in row and pd.notna(row["open_interest"]) else None,
                    "source_provider": provider_name[:32],
                    "is_adjusted": bool(row.get("is_adjusted", "yfinance" in provider_name.lower())),
                }
            )
        rows = dedup_ohlcv_rows(rows)
        if rows:
            stmt = pg_insert(OHLCVBar).values(rows).on_conflict_do_nothing(
                index_elements=["instrument_id", "timeframe", "timestamp"]
            )
            await db.execute(stmt)
            await db.commit()

    async def list_instruments_with_quotes(
        self,
        db: Optional[AsyncSession],
        exchange: Optional[str] = None,
        index_filter: Optional[str] = None,
        query: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[InstrumentOut]:
        """Return active NSE/BSE universe with optional exchange/index/search filter & cached quotes."""
        instruments: List[Instrument] = []
        if db is not None:
            try:
                instruments = await self.seed_universe(db)
            except Exception as exc:
                logger.warning("seed_universe_fallback", error=str(exc))

        if not instruments:
            universe = self.data_engine.list_universe(exchange=exchange, index_filter=index_filter)
            source = [
                InstrumentOut(
                    symbol=u.symbol,
                    yahoo_symbol=u.yahoo_symbol,
                    name=u.name,
                    exchange=u.exchange,
                    sector=u.sector,
                    instrument_type=u.instrument_type,
                    isin=u.isin,
                    tick_size=u.tick_size,
                    lot_size=u.lot_size,
                    index_memberships=list(u.index_memberships),
                    surveillance_tier=u.surveillance_tier,
                    fno_ban_active=u.fno_ban_active,
                )
                for u in universe
            ]
        else:
            filtered = []
            for i in instruments:
                if exchange and i.exchange.upper() != exchange.upper():
                    continue
                if index_filter and index_filter.upper() not in (i.index_memberships or []):
                    continue
                filtered.append(i)
            source = [
                InstrumentOut(
                    symbol=i.symbol,
                    yahoo_symbol=i.yahoo_symbol,
                    name=i.name,
                    exchange=i.exchange,
                    sector=i.sector,
                    instrument_type=i.instrument_type,
                    isin=i.isin,
                    tick_size=i.tick_size,
                    lot_size=i.lot_size,
                    index_memberships=list(i.index_memberships or []),
                    surveillance_tier=i.surveillance_tier,
                    fno_ban_active=i.fno_ban_active,
                )
                for i in filtered
            ]

        if query and query.strip():
            q_low = query.strip().lower()
            exact = []
            prefix = []
            partial = []
            for item in source:
                s_l = item.symbol.lower()
                n_l = item.name.lower()
                sec_l = (item.sector or "").lower()
                isin_l = (item.isin or "").lower()
                if s_l == q_low or isin_l == q_low:
                    exact.append(item)
                elif s_l.startswith(q_low) or n_l.startswith(q_low):
                    prefix.append(item)
                elif q_low in s_l or q_low in n_l or q_low in sec_l or q_low in isin_l:
                    partial.append(item)
            source = exact + prefix + partial

        if limit is not None and limit > 0:
            source = source[:limit]

        redis_client = await get_ready_redis_client()
        if redis_client is not None and source:
            try:
                keys = [f"bitstockz:ohlcv:{item.symbol}:{item.exchange}:1d" for item in source]
                vals = await redis_client.mget(keys)
                for item, raw in zip(source, vals):
                    if raw:
                        parsed = json.loads(raw)
                        item.last_price = parsed.get("last_price")
                        item.change_pct = parsed.get("change_pct")
                        item.volume = parsed.get("volume")
            except Exception:
                mark_redis_unavailable()

        if source and any(item.last_price is None for item in source):
            now_m = time.monotonic()
            if not self._bhav_quotes_cache or (now_m - self._bhav_quotes_cache[0]) >= 60.0:
                self._bhav_quotes_cache = (now_m, self.data_engine.bhavcopy_store.get_latest_quotes())
            bhav_quotes = self._bhav_quotes_cache[1]
            for item in source:
                if item.last_price is None and item.exchange == "NSE" and item.instrument_type == "EQUITY":
                    q = bhav_quotes.get(item.symbol)
                    if q:
                        item.last_price = float(q["last_price"]) if q.get("last_price") is not None else None
                        item.change_pct = float(q["change_pct"]) if q.get("change_pct") is not None else None
                        item.volume = int(q["volume"]) if q.get("volume") is not None else None

        return source

    async def get_market_overview(self, db: Optional[AsyncSession] = None, force_refresh: bool = False) -> MarketOverviewResponse:
        """Compute live NIFTY/SENSEX/IndiaVIX pulse, sector performance, breadth & dataset provenance (cached + batched)."""
        now_mono = time.monotonic()
        if not force_refresh and self._overview_cache and (now_mono - self._overview_cache[0]) < self.settings.CACHE_OVERVIEW_TTL_SECONDS:
            return self._overview_cache[1]

        redis_client = await get_ready_redis_client()
        if not force_refresh and redis_client is not None:
            try:
                cached_json = await redis_client.get("bitstockz:market:overview")
                if cached_json:
                    parsed_ov = MarketOverviewResponse.model_validate_json(cached_json)
                    self._overview_cache = (now_mono, parsed_ov)
                    return parsed_ov
            except Exception as exc:
                mark_redis_unavailable()
                count = record_swallowed_error("market.redis_overview_get", exc)
                logger.warning(
                    "market_overview_redis_read_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    swallowed_count=count,
                )

        bench_specs = [("NIFTY50", "NIFTY 50", "NSE"), ("BANKNIFTY", "NIFTY BANK", "NSE"), ("SENSEX", "BSE SENSEX", "BSE"), ("INDIAVIX", "INDIA VIX", "NSE")]
        sector_specs = [("BANKNIFTY", "Banking", "NSE"), ("NIFTYIT", "IT", "NSE"), ("NIFTYAUTO", "Auto", "NSE"), ("NIFTYPHARMA", "Pharma", "NSE"), ("NIFTYFINSERVICE", "Fin Services", "NSE")]
        breadth_syms = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL", "ITC", "LT", "SUNPHARMA"]

        # Fetch all distinct instruments in parallel batches (deduplicating BANKNIFTY)
        unique_items = list(dict.fromkeys([(s, ex) for s, _, ex in bench_specs + sector_specs] + [(s, "NSE") for s in breadth_syms]))
        batch_reports = await asyncio.to_thread(
            self.data_engine.fetch_batch_ohlcv,
            unique_items,
            "1d",
            "6mo",
            2,
            False,
            6,
        )

        benchmarks: List[BenchmarkPulse] = []
        nifty_df = pd.DataFrame()
        india_vix_val: Optional[float] = None
        india_vix_chg: Optional[float] = None
        failed_warnings: List[str] = []
        caps = self.data_engine.list_provider_capabilities()
        has_live_broker = any(c["configured"] and c["freshness_class"] == FreshnessStatus.LIVE.value for c in caps)
        dominant_source = self.data_engine.last_fetch_meta.get("provider_name", "none")
        dominant_freshness = self.data_engine.last_fetch_meta.get("freshness_status", FreshnessStatus.UNAVAILABLE.value)
        if dominant_source == "none":
            for rep in batch_reports.values():
                if rep and rep.passed and rep.source_provider:
                    dominant_source = rep.source_provider
                    dominant_freshness = rep.freshness_status or FreshnessStatus.DELAYED.value
                    break

        for sym, name, ex in bench_specs:
            report = batch_reports.get((sym, ex))
            if report and report.passed and len(report.cleaned_df) >= 2:
                df = self.tech_engine.compute_dataframe(report.cleaned_df)
                if sym == "NIFTY50":
                    nifty_df = df
                last_c = float(df["close"].iloc[-1])
                prev_c = float(df["close"].iloc[-2])
                chg = ((last_c / prev_c) - 1.0) * 100.0 if prev_c else 0.0
                if sym == "INDIAVIX":
                    india_vix_val = round(last_c, 2)
                    india_vix_chg = round(chg, 2)
                benchmarks.append(BenchmarkPulse(symbol=sym, name=name, last_price=round(last_c, 2), change_pct=round(chg, 2)))
            else:
                if report:
                    failed_warnings.extend(report.warnings)
                benchmarks.append(BenchmarkPulse(symbol=sym, name=name))

        sector_perf: List[SectorPerformanceOut] = []
        for sym, sector_label, ex in sector_specs:
            rep = batch_reports.get((sym, ex))
            if rep and rep.passed and len(rep.cleaned_df) >= 2:
                lc = float(rep.cleaned_df["close"].iloc[-1])
                pc = float(rep.cleaned_df["close"].iloc[-2])
                chg = ((lc / pc) - 1.0) * 100.0 if pc else 0.0
                sector_perf.append(SectorPerformanceOut(symbol=sym, sector=sector_label, last_price=round(lc, 2), change_pct=round(chg, 2)))
            else:
                sector_perf.append(SectorPerformanceOut(symbol=sym, sector=sector_label))

        regime_info = self.intel_engine.classify_regime(nifty_df)

        advancing = 0
        declining = 0
        for sym in breadth_syms:
            rep = batch_reports.get((sym, "NSE"))
            if rep and rep.passed and len(rep.cleaned_df) >= 2:
                if float(rep.cleaned_df["close"].iloc[-1]) > float(rep.cleaned_df["close"].iloc[-2]):
                    advancing += 1
                else:
                    declining += 1

        checked = advancing + declining
        breadth_pct = round((advancing / checked) * 100.0, 1) if checked > 0 else 50.0
        adr = round(advancing / max(declining, 1), 2) if checked > 0 else None

        has_udiff_dir = any(
            c["configured"] and c["provider_name"] == "udiff_bhavcopy" for c in caps
        )

        ingested_overrides: Dict[str, Dict[str, object]] = {}
        if db is not None:
            try:
                res = await db.execute(
                    select(IndiaMarketIntelRecord).order_by(IndiaMarketIntelRecord.ingested_at.desc()).limit(50)
                )
                for rec in res.scalars().all():
                    if rec.dataset_key not in ingested_overrides:
                        ingested_overrides[rec.dataset_key] = {
                            "source": rec.source,
                            "availability_status": rec.availability_status,
                            "last_updated": rec.ingested_at.isoformat(),
                            "summary": rec.payload,
                        }
                # Persist periodic MarketRegimeSnapshot cleanly
                db.add(
                    MarketRegimeSnapshot(
                        benchmark_symbol="NIFTY50",
                        regime=regime_info["regime"],
                        volatility_annualized_pct=float(regime_info["volatility_annualized_pct"]),
                        trend_strength_adx=float(regime_info["trend_strength_adx"]),
                        breadth_advancing_pct=breadth_pct,
                        risk_appetite_score=float(regime_info["risk_appetite_score"]),
                        diagnostics={"notes": regime_info.get("notes", ""), "india_vix": india_vix_val},
                    )
                )
                await db.commit()
            except Exception as exc:
                count = record_swallowed_error("market.overview_db_commit", exc)
                logger.warning(
                    "market_overview_db_commit_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    swallowed_count=count,
                )
                try:
                    await db.rollback()
                except Exception as rb_exc:
                    rb_count = record_swallowed_error("market.overview_db_rollback", rb_exc)
                    logger.warning(
                        "market_overview_db_rollback_failed",
                        error=str(rb_exc),
                        error_type=type(rb_exc).__name__,
                        swallowed_count=rb_count,
                    )

        datasets_raw = build_india_datasets_status(
            has_live_broker=has_live_broker,
            has_udiff_dir=has_udiff_dir,
            ingested_overrides=ingested_overrides,
        )
        india_datasets = [IndiaDatasetStatusOut(**d) for d in datasets_raw]
        now_ist = datetime.now(tz=IST)

        overview_resp = MarketOverviewResponse(
            market_status=self.data_engine.get_market_session_status(now_ist),
            ist_timestamp=now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
            ict_killzone=self.ict_engine.detect_ist_killzone(now_ist),
            regime=regime_info["regime"],
            volatility_annualized_pct=regime_info["volatility_annualized_pct"],
            india_vix=india_vix_val,
            india_vix_change_pct=india_vix_chg,
            trend_strength_adx=regime_info["trend_strength_adx"],
            breadth_advancing_pct=breadth_pct,
            advance_decline_ratio=adr,
            risk_appetite_score=regime_info["risk_appetite_score"],
            data_source=str(dominant_source),
            freshness_status=str(dominant_freshness),
            last_successful_update=now_ist.isoformat() if dominant_source != "none" else None,
            failed_provider_warnings=list(dict.fromkeys(failed_warnings))[:5],
            benchmarks=benchmarks,
            sector_performance=sector_perf,
            india_datasets=india_datasets,
            notes=regime_info["notes"],
        )
        self._overview_cache = (now_mono, overview_resp)
        if redis_client is not None:
            try:
                await redis_client.setex(
                    "bitstockz:market:overview",
                    self.settings.CACHE_OVERVIEW_TTL_SECONDS,
                    overview_resp.model_dump_json(),
                )
            except Exception as exc:
                mark_redis_unavailable()
                count = record_swallowed_error("market.redis_overview_get", exc)
                logger.warning(
                    "market_overview_redis_read_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    swallowed_count=count,
                )
        return overview_resp


_SHARED_MARKET_SERVICE: Optional[MarketService] = None


def get_shared_market_service() -> MarketService:
    """Return shared singleton MarketService instance."""
    global _SHARED_MARKET_SERVICE
    if _SHARED_MARKET_SERVICE is None:
        _SHARED_MARKET_SERVICE = MarketService()
    return _SHARED_MARKET_SERVICE
