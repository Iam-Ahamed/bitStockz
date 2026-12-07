"""NSE/BSE Instrument ORM model with provider tokens and regulatory metadata."""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Instrument(Base):
    """Represents a tradeable Indian equity or market index on NSE/BSE."""

    __tablename__ = "instruments"
    __table_args__ = (
        UniqueConstraint("symbol", "exchange", name="uq_instruments_symbol_exchange"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    yahoo_symbol: Mapped[str] = mapped_column(String(40), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    sector: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    instrument_type: Mapped[str] = mapped_column(String(20), nullable=False, default="EQUITY")
    isin: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, index=True)
    bse_code: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    series: Mapped[str] = mapped_column(String(10), nullable=False, default="EQ")
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    tick_size: Mapped[float] = mapped_column(Float, nullable=False, default=0.05)

    # Provider-specific instrument tokens / keys
    kite_token: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    upstox_instrument_key: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    angel_token: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    dhan_security_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # Index memberships & regulatory restrictions
    index_memberships: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    surveillance_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="NONE")
    fno_ban_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    circuit_limit_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    bars = relationship("OHLCVBar", back_populates="instrument", cascade="all, delete-orphan")
    signals = relationship("TradingSignal", back_populates="instrument", cascade="all, delete-orphan")
    corporate_actions = relationship(
        "CorporateAction", back_populates="instrument", cascade="all, delete-orphan"
    )
