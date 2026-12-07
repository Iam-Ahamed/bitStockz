"""Market regime and intelligence snapshot ORM model."""

from datetime import datetime
from typing import Any, Dict

from sqlalchemy import JSON, DateTime, Float, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class MarketRegimeSnapshot(Base):
    """Stores periodic NSE/BSE broad market intelligence and regime classification."""

    __tablename__ = "market_regime_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    benchmark_symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    regime: Mapped[str] = mapped_column(String(32), nullable=False)
    volatility_annualized_pct: Mapped[float] = mapped_column(Float, nullable=False)
    trend_strength_adx: Mapped[float] = mapped_column(Float, nullable=False)
    breadth_advancing_pct: Mapped[float] = mapped_column(Float, nullable=False)
    risk_appetite_score: Mapped[float] = mapped_column(Float, nullable=False)
    diagnostics: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
