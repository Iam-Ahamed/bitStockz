"""Research Lab experiment records.

Creates the immutable ``research_experiments`` audit table.  Governance state
(champion pointer, approvals, paper ledger) lives in ``signal_state`` via the shared
state store, so it needs no schema here.

Revision ID: 20261210_0006
Revises: 20261208_0005
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261210_0006"
down_revision: Union[str, None] = "20261208_0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "research_experiments",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("hypothesis_id", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("category", sa.String(length=40), nullable=False),
        sa.Column("family", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("code_version", sa.String(length=64), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False, server_default="short_term"),
        sa.Column("params", sa.JSON(), nullable=False),
        sa.Column("feature_toggles", sa.JSON(), nullable=False),
        sa.Column("param_grid_size", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("dataset", sa.JSON(), nullable=False),
        sa.Column("splits", sa.JSON(), nullable=False),
        sa.Column("cost_assumptions", sa.JSON(), nullable=False),
        sa.Column("combo_trials", sa.JSON(), nullable=False),
        sa.Column("feature_ablation", sa.JSON(), nullable=False),
        sa.Column("metrics_is", sa.JSON(), nullable=False),
        sa.Column("metrics_oos", sa.JSON(), nullable=False),
        sa.Column("metrics_paper_replay", sa.JSON(), nullable=False),
        sa.Column("acceptance", sa.JSON(), nullable=False),
        sa.Column("promotion_check", sa.JSON(), nullable=False),
        sa.Column("decision_reasons", sa.JSON(), nullable=False),
        sa.Column("analyst", sa.JSON(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_research_experiments_hypothesis_id", "research_experiments", ["hypothesis_id"])
    op.create_index("ix_research_experiments_category", "research_experiments", ["category"])
    op.create_index("ix_research_experiments_status", "research_experiments", ["status"])
    op.create_index("ix_research_experiments_created_at", "research_experiments", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_research_experiments_created_at", table_name="research_experiments")
    op.drop_index("ix_research_experiments_status", table_name="research_experiments")
    op.drop_index("ix_research_experiments_category", table_name="research_experiments")
    op.drop_index("ix_research_experiments_hypothesis_id", table_name="research_experiments")
    op.drop_table("research_experiments")
