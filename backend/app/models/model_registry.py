"""ML model registry and drift monitoring ORM model."""

from datetime import datetime
from typing import Any, Dict

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class MLModelRecord(Base):
    """Tracks trained ML models, validation metrics, and production drift status."""

    __tablename__ = "ml_model_records"
    __table_args__ = (
        Index("ix_ml_model_sym_hor_active", "symbol", "horizon", "is_active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    algorithm: Mapped[str] = mapped_column(String(32), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    horizon: Mapped[str] = mapped_column(String(24), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)

    train_samples: Mapped[int] = mapped_column(Integer, nullable=False)
    validation_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    validation_roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    drift_psi: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    feature_importance: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    hyperparameters: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
