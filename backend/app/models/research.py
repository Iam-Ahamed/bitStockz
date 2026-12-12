"""Research Lab experiment records (immutable, reproducible audit trail)."""

from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import JSON, DateTime, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ResearchExperiment(Base):
    """One fully reproducible research experiment.

    The configuration and result columns are written once at creation and never
    edited, so any experiment can be re-derived from its stored inputs.  ``status``
    is the only mutable column and only moves forward through the governance
    lifecycle (CHALLENGER -> CHAMPION/REJECTED); every transition is also appended
    to the governance audit log.
    """

    __tablename__ = "research_experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    hypothesis_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    category: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    family: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    code_version: Mapped[str] = mapped_column(String(64), nullable=False)
    horizon: Mapped[str] = mapped_column(String(24), nullable=False, default="short_term")

    params: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    feature_toggles: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    param_grid_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    dataset: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    splits: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    cost_assumptions: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    combo_trials: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    feature_ablation: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    metrics_is: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    metrics_oos: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    metrics_paper_replay: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    acceptance: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    promotion_check: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    decision_reasons: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    analyst: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
