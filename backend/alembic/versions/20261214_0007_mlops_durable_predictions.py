"""Extend mlops_predictions for durable universe-wide predictions and mature cost-adjusted labels.

Revision ID: 20261214_0007
Revises: 20261210_0006
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261214_0007"
down_revision: Union[str, None] = "20261210_0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column("mlops_predictions", "predicted_prob", existing_type=sa.Float(), nullable=True)
    op.alter_column("mlops_predictions", "model_agreement", existing_type=sa.Float(), nullable=True)
    op.alter_column(
        "mlops_predictions",
        "predicted_direction",
        existing_type=sa.String(length=8),
        type_=sa.String(length=16),
        nullable=False,
    )

    op.add_column("mlops_predictions", sa.Column("idempotency_key", sa.String(length=180), nullable=True))
    op.add_column("mlops_predictions", sa.Column("sector", sa.String(length=64), nullable=True))
    op.add_column(
        "mlops_predictions",
        sa.Column("model_version", sa.String(length=64), nullable=False, server_default="unavailable"),
    )
    op.add_column(
        "mlops_predictions",
        sa.Column("model_scope", sa.String(length=24), nullable=False, server_default="unavailable"),
    )
    op.add_column("mlops_predictions", sa.Column("bar_timestamp", sa.DateTime(timezone=True), nullable=True))
    op.add_column("mlops_predictions", sa.Column("base_rate", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("stop_loss", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("target_1", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("target_2", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("decision_tier", sa.String(length=32), nullable=True))
    op.add_column("mlops_predictions", sa.Column("action", sa.String(length=16), nullable=True))
    op.add_column(
        "mlops_predictions",
        sa.Column("gate_results", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.add_column("mlops_predictions", sa.Column("feature_snapshot", sa.JSON(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("feature_ref", sa.String(length=128), nullable=True))
    op.add_column(
        "mlops_predictions",
        sa.Column("outcome_status", sa.String(length=32), nullable=False, server_default="PENDING"),
    )
    op.add_column("mlops_predictions", sa.Column("exit_price", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("exit_bar_timestamp", sa.DateTime(timezone=True), nullable=True))
    op.add_column("mlops_predictions", sa.Column("exit_reason", sa.String(length=32), nullable=True))
    op.add_column("mlops_predictions", sa.Column("gross_return_pct", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("cost_bps", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("net_return_pct", sa.Float(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("net_expectancy_label", sa.Integer(), nullable=True))
    op.add_column("mlops_predictions", sa.Column("paper_trade_id", sa.String(length=64), nullable=True))
    op.add_column("mlops_predictions", sa.Column("error_detail", sa.Text(), nullable=True))

    op.create_index("ix_mlops_predictions_idempotency_key", "mlops_predictions", ["idempotency_key"], unique=True)
    op.create_index("ix_mlops_pred_bar_ts", "mlops_predictions", ["bar_timestamp"])
    op.create_index("ix_mlops_pred_horizon_regime", "mlops_predictions", ["horizon", "regime"])
    op.create_index("ix_mlops_pred_sector_status", "mlops_predictions", ["sector", "status"])
    op.create_index("ix_mlops_pred_outcome_status", "mlops_predictions", ["outcome_status"])


def downgrade() -> None:
    op.drop_index("ix_mlops_pred_outcome_status", table_name="mlops_predictions")
    op.drop_index("ix_mlops_pred_sector_status", table_name="mlops_predictions")
    op.drop_index("ix_mlops_pred_horizon_regime", table_name="mlops_predictions")
    op.drop_index("ix_mlops_pred_bar_ts", table_name="mlops_predictions")
    op.drop_index("ix_mlops_predictions_idempotency_key", table_name="mlops_predictions")

    for col in (
        "error_detail",
        "paper_trade_id",
        "net_expectancy_label",
        "net_return_pct",
        "cost_bps",
        "gross_return_pct",
        "exit_reason",
        "exit_bar_timestamp",
        "exit_price",
        "outcome_status",
        "feature_ref",
        "feature_snapshot",
        "gate_results",
        "action",
        "decision_tier",
        "target_2",
        "target_1",
        "stop_loss",
        "base_rate",
        "bar_timestamp",
        "model_scope",
        "model_version",
        "sector",
        "idempotency_key",
    ):
        op.drop_column("mlops_predictions", col)

    op.alter_column(
        "mlops_predictions",
        "predicted_direction",
        existing_type=sa.String(length=16),
        type_=sa.String(length=8),
        nullable=False,
    )
    op.alter_column("mlops_predictions", "model_agreement", existing_type=sa.Float(), nullable=False)
    op.alter_column("mlops_predictions", "predicted_prob", existing_type=sa.Float(), nullable=False)
