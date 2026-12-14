"""Relational persistence ORM models for watchlists, screeners, paper trades, alerts, and MLOps."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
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


class Watchlist(Base):
    """User watchlist persisted in PostgreSQL."""

    __tablename__ = "watchlists"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    items = relationship("WatchlistItem", back_populates="watchlist", cascade="all, delete-orphan")


class WatchlistItem(Base):
    """Instrument membership inside a watchlist."""

    __tablename__ = "watchlist_items"
    __table_args__ = (
        UniqueConstraint("watchlist_id", "symbol", "exchange", name="uq_watchlist_item_sym_exch"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    watchlist_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("watchlists.id", ondelete="CASCADE"), nullable=False, index=True
    )
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    watchlist = relationship("Watchlist", back_populates="items")


class SavedScreener(Base):
    """Saved AI Stock Screener preset persisted in PostgreSQL."""

    __tablename__ = "saved_screeners"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    filters: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class PaperTrade(Base):
    """Simulated paper trade ledger for capital-protected validation."""

    __tablename__ = "paper_trades"
    __table_args__ = (Index("ix_paper_trades_status_opened", "status", "opened_at"),)

    trade_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    direction: Mapped[str] = mapped_column(String(8), nullable=False)
    horizon: Mapped[str] = mapped_column(String(24), nullable=False, default="short_term")
    strategy_name: Mapped[str] = mapped_column(String(80), nullable=False, default="MANUAL_PAPER")
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    stop_loss: Mapped[float] = mapped_column(Float, nullable=False)
    target_1: Mapped[float] = mapped_column(Float, nullable=False)
    target_2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="OPEN")
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    exit_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    realized_pnl_inr: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    realized_return_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    closed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class AlertPreferenceRecord(Base):
    """Persisted multi-channel alert routing preferences."""

    __tablename__ = "alert_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    in_app_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    telegram_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    telegram_bot_token: Mapped[str] = mapped_column(Text, nullable=False, default="")
    telegram_chat_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    email_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    smtp_host: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    smtp_port: Mapped[int] = mapped_column(Integer, nullable=False, default=587)
    smtp_user: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    smtp_password: Mapped[str] = mapped_column(Text, nullable=False, default="")
    email_to: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    web_push_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    web_push_webhook_url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    min_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=65.0)
    enabled_event_types: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class AlertEvent(Base):
    """Persisted monitoring & signal alert audit trail."""

    __tablename__ = "alert_events"
    __table_args__ = (Index("ix_alert_events_created", "created_at"),)

    alert_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    horizon: Mapped[str] = mapped_column(String(24), nullable=False, default="short_term")
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="INFO")
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    delivery: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class MLOpsPredictionRecord(Base):
    """Durable universe-wide prediction & mature-label ledger.

    Persists every scored opportunity (including IDEA, WAIT and unavailable-model rows)
    with idempotency keys and keeps market-prediction outcomes strictly separate from
    paper-trade execution fills/P&L in ``paper_trades``.
    """

    __tablename__ = "mlops_predictions"
    __table_args__ = (
        Index("ix_mlops_pred_sym_status", "symbol", "horizon", "status"),
        Index("ix_mlops_pred_bar_ts", "bar_timestamp"),
        Index("ix_mlops_pred_horizon_regime", "horizon", "regime"),
        Index("ix_mlops_pred_sector_status", "sector", "status"),
        Index("ix_mlops_pred_outcome_status", "outcome_status"),
    )

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(180), unique=True, index=True, nullable=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    exchange: Mapped[str] = mapped_column(String(10), nullable=False, default="NSE")
    sector: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    horizon: Mapped[str] = mapped_column(String(24), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False, default="1d")
    bar_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="unavailable")
    model_scope: Mapped[str] = mapped_column(String(24), nullable=False, default="unavailable")
    predicted_direction: Mapped[str] = mapped_column(String(16), nullable=False, default="UNAVAILABLE")
    predicted_prob: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    base_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    stop_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    regime: Mapped[str] = mapped_column(String(32), nullable=False, default="UNKNOWN")
    decision_tier: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    action: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    strategy_name: Mapped[str] = mapped_column(String(80), nullable=False, default="ML_ENSEMBLE")
    model_agreement: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gate_results: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    feature_snapshot: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    feature_ref: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    horizon_bars: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="PENDING_HORIZON")
    outcome_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    exit_bar_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    exit_reason: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    gross_return_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cost_bps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    net_return_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    actual_return_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    actual_up: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    net_expectancy_label: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    paper_trade_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    verified_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
