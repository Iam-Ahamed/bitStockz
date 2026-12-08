"""Explainable trading signal ORM model."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class TradingSignal(Base):
    """Persisted BUY/SELL/WAIT signal with risk management and rationale."""

    __tablename__ = "trading_signals"
    __table_args__ = (
        Index("ix_signals_instrument_horizon", "instrument_id", "horizon", "generated_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instrument_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("instruments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    horizon: Mapped[str] = mapped_column(String(24), nullable=False)  # scalping, intraday, short_term, swing
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    action: Mapped[str] = mapped_column(String(8), nullable=False)  # BUY, SELL, WAIT

    signal_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    strategy_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    strategy_name: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    entry_type: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    signal_status: Mapped[str] = mapped_column(String(24), nullable=False, default="ACTIVE")
    invalidation_condition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    entry_zone: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    gate_pass_fail_map: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    risk_gate_audit: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    blocking_reasons: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    data_timestamp: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    data_freshness_label: Mapped[str] = mapped_column(String(24), nullable=False, default="LIVE")
    realized_outcome: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    composite_score: Mapped[float] = mapped_column(Float, nullable=False)
    ml_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    stop_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_reward_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    expected_return_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    suggested_position_qty: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    regime: Mapped[str] = mapped_column(String(32), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    component_scores: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    shap_drivers: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    instrument = relationship("Instrument", back_populates="signals")
