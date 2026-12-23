"""Time-series OHLCV, delivery, watermark, and corporate action ORM models."""

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

_IST = ZoneInfo("Asia/Kolkata")


def normalize_ohlcv_timestamp(ts: Any, timeframe: str) -> datetime:
    """Normalize OHLCV bar timestamps; 1d bars use midnight IST (00:00:00+05:30)."""
    dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if timeframe == "1d":
        ist_dt = dt.astimezone(_IST)
        return ist_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return dt


def dedup_ohlcv_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate OHLCV row dicts by (instrument_id, timeframe, timestamp), keeping latest."""
    by_key: Dict[tuple[int, str, datetime], Dict[str, Any]] = {}
    for row in rows:
        key = (int(row["instrument_id"]), str(row["timeframe"]), row["timestamp"])
        by_key[key] = row
    return list(by_key.values())


class OHLCVBar(Base):
    """Validated OHLCV + delivery + OI bar indexed for time-series queries."""

    __tablename__ = "ohlcv_bars"

    instrument_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("instruments.id", ondelete="CASCADE"), primary_key=True
    )
    timeframe: Mapped[str] = mapped_column(String(10), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)

    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    vwap: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Indian exchange microstructure & EOD bhavcopy fields
    delivery_qty: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    delivery_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    traded_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    open_interest: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    source_provider: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    is_adjusted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    instrument = relationship("Instrument", back_populates="bars")


class IngestionWatermark(Base):
    """Tracks incremental ingestion watermarks and provider freshness per symbol/timeframe."""

    __tablename__ = "ingestion_watermarks"
    __table_args__ = (
        UniqueConstraint("symbol", "exchange", "timeframe", name="uq_watermark_sym_exch_tf"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    last_bar_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_successful_update: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    source_provider: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    freshness_status: Mapped[str] = mapped_column(String(24), nullable=False, default="UNAVAILABLE")
    bars_ingested: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class CorporateAction(Base):
    """Splits, bonuses, dividends, and rights issues used for price/volume adjustment."""

    __tablename__ = "corporate_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instrument_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("instruments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    action_type: Mapped[str] = mapped_column(String(24), nullable=False)  # SPLIT, BONUS, DIVIDEND
    ex_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    ratio_numerator: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    ratio_denominator: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    cash_amount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="NSE_CORP_ACTIONS")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    instrument = relationship("Instrument", back_populates="corporate_actions")


class IndiaMarketIntelRecord(Base):
    """Stores India-specific datasets (FII/DII, F&O ban, ASM/GSM, PCR, deals, announcements)."""

    __tablename__ = "india_market_intel_records"
    __table_args__ = (
        Index("ix_india_intel_dataset_ingested", "dataset_key", "ingested_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_key: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    symbol: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(80), nullable=False)
    update_frequency: Mapped[str] = mapped_column(String(32), nullable=False)
    availability_status: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
