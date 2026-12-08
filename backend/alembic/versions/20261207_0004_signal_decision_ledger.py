"""Add full Signal Decision Ledger audit & outcome columns to trading_signals.

Revision ID: 20261207_0004
Revises: 20261207_0003
Create Date: 2026-12-07
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261207_0004"
down_revision: Union[str, None] = "20261207_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("trading_signals", sa.Column("strategy_id", sa.String(length=80), nullable=True))
    op.add_column("trading_signals", sa.Column("entry_type", sa.String(length=24), nullable=True))
    op.add_column("trading_signals", sa.Column("gate_pass_fail_map", sa.JSON(), server_default="{}", nullable=False))
    op.add_column("trading_signals", sa.Column("risk_gate_audit", sa.JSON(), server_default="{}", nullable=False))
    op.add_column("trading_signals", sa.Column("blocking_reasons", sa.JSON(), server_default="[]", nullable=False))
    op.add_column("trading_signals", sa.Column("data_timestamp", sa.String(length=64), nullable=True))
    op.add_column("trading_signals", sa.Column("data_freshness_label", sa.String(length=24), server_default="LIVE", nullable=False))
    op.add_column("trading_signals", sa.Column("realized_outcome", sa.JSON(), server_default="{}", nullable=False))


def downgrade() -> None:
    op.drop_column("trading_signals", "realized_outcome")
    op.drop_column("trading_signals", "data_freshness_label")
    op.drop_column("trading_signals", "data_timestamp")
    op.drop_column("trading_signals", "blocking_reasons")
    op.drop_column("trading_signals", "risk_gate_audit")
    op.drop_column("trading_signals", "gate_pass_fail_map")
    op.drop_column("trading_signals", "entry_type")
    op.drop_column("trading_signals", "strategy_id")
