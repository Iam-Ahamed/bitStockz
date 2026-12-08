"""Shared JSON document state table backing the multi-process StateStore."""

from datetime import datetime
from typing import Any, Dict

from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.types import JSON
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class SignalState(Base):
    """One shared JSON document per state domain (automation, alerts, ledger, mlops...)."""

    __tablename__ = "signal_state"

    domain: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
