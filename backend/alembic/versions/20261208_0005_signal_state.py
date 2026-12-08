"""Shared multi-process state table (signal_state).

Replaces the JSON state files owned by whichever process touched them last, so the
API and Celery workers read the same automation/alerts/mlops/ledger state.

Revision ID: 20261208_0005
Revises: 20261207_0004
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261208_0005"
down_revision: Union[str, None] = "20261207_0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "signal_state",
        sa.Column("domain", sa.String(length=64), primary_key=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("signal_state")
