"""Extend market data schema for provider tokens, delivery, watermarks, corp actions & India intel.

Revision ID: 20261204_0002
Revises: 20261204_0001
Create Date: 2026-12-04
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261204_0002"
down_revision: Union[str, None] = "20261204_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Extend instruments with dynamic master tokens and regulatory flags
    op.add_column("instruments", sa.Column("bse_code", sa.String(length=16), nullable=True))
    op.add_column("instruments", sa.Column("series", sa.String(length=10), server_default="EQ", nullable=False))
    op.add_column("instruments", sa.Column("tick_size", sa.Float(), server_default="0.05", nullable=False))
    op.add_column("instruments", sa.Column("kite_token", sa.String(length=32), nullable=True))
    op.add_column("instruments", sa.Column("upstox_instrument_key", sa.String(length=48), nullable=True))
    op.add_column("instruments", sa.Column("angel_token", sa.String(length=32), nullable=True))
    op.add_column("instruments", sa.Column("dhan_security_id", sa.String(length=32), nullable=True))
    op.add_column("instruments", sa.Column("index_memberships", sa.JSON(), server_default="[]", nullable=False))
    op.add_column("instruments", sa.Column("surveillance_tier", sa.String(length=32), server_default="NONE", nullable=False))
    op.add_column("instruments", sa.Column("fno_ban_active", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.add_column("instruments", sa.Column("circuit_limit_pct", sa.Float(), nullable=True))
    op.create_index(op.f("ix_instruments_isin"), "instruments", ["isin"], unique=False)

    # Extend ohlcv_bars with delivery, traded value, OI, provider provenance
    op.add_column("ohlcv_bars", sa.Column("delivery_qty", sa.BigInteger(), nullable=True))
    op.add_column("ohlcv_bars", sa.Column("delivery_pct", sa.Float(), nullable=True))
    op.add_column("ohlcv_bars", sa.Column("traded_value", sa.Float(), nullable=True))
    op.add_column("ohlcv_bars", sa.Column("open_interest", sa.BigInteger(), nullable=True))
    op.add_column("ohlcv_bars", sa.Column("source_provider", sa.String(length=32), server_default="unknown", nullable=False))
    op.add_column("ohlcv_bars", sa.Column("is_adjusted", sa.Boolean(), server_default=sa.false(), nullable=False))

    # Incremental ingestion watermarks
    op.create_table(
        "ingestion_watermarks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("last_bar_timestamp", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_successful_update", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source_provider", sa.String(length=32), nullable=False),
        sa.Column("freshness_status", sa.String(length=24), nullable=False),
        sa.Column("bars_ingested", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_watermarks")),
        sa.UniqueConstraint("symbol", "exchange", "timeframe", name="uq_watermark_sym_exch_tf"),
    )
    op.create_index(op.f("ix_ingestion_watermarks_symbol"), "ingestion_watermarks", ["symbol"], unique=False)

    # Corporate actions table
    op.create_table(
        "corporate_actions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("instrument_id", sa.Integer(), nullable=False),
        sa.Column("action_type", sa.String(length=24), nullable=False),
        sa.Column("ex_date", sa.Date(), nullable=False),
        sa.Column("ratio_numerator", sa.Float(), nullable=False),
        sa.Column("ratio_denominator", sa.Float(), nullable=False),
        sa.Column("cash_amount", sa.Float(), nullable=False),
        sa.Column("remarks", sa.Text(), nullable=True),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["instrument_id"], ["instruments.id"], name=op.f("fk_corporate_actions_instrument_id_instruments"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_corporate_actions")),
    )
    op.create_index(op.f("ix_corporate_actions_ex_date"), "corporate_actions", ["ex_date"], unique=False)
    op.create_index(op.f("ix_corporate_actions_instrument_id"), "corporate_actions", ["instrument_id"], unique=False)

    # India-specific market intelligence records
    op.create_table(
        "india_market_intel_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("dataset_key", sa.String(length=48), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=True),
        sa.Column("as_of_date", sa.Date(), nullable=False),
        sa.Column("source", sa.String(length=80), nullable=False),
        sa.Column("update_frequency", sa.String(length=32), nullable=False),
        sa.Column("availability_status", sa.String(length=32), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_india_market_intel_records")),
    )
    op.create_index(op.f("ix_india_market_intel_records_as_of_date"), "india_market_intel_records", ["as_of_date"], unique=False)
    op.create_index(op.f("ix_india_market_intel_records_dataset_key"), "india_market_intel_records", ["dataset_key"], unique=False)
    op.create_index(op.f("ix_india_market_intel_records_symbol"), "india_market_intel_records", ["symbol"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_india_market_intel_records_symbol"), table_name="india_market_intel_records")
    op.drop_index(op.f("ix_india_market_intel_records_dataset_key"), table_name="india_market_intel_records")
    op.drop_index(op.f("ix_india_market_intel_records_as_of_date"), table_name="india_market_intel_records")
    op.drop_table("india_market_intel_records")

    op.drop_index(op.f("ix_corporate_actions_instrument_id"), table_name="corporate_actions")
    op.drop_index(op.f("ix_corporate_actions_ex_date"), table_name="corporate_actions")
    op.drop_table("corporate_actions")

    op.drop_index(op.f("ix_ingestion_watermarks_symbol"), table_name="ingestion_watermarks")
    op.drop_table("ingestion_watermarks")

    for col in ("is_adjusted", "source_provider", "open_interest", "traded_value", "delivery_pct", "delivery_qty"):
        op.drop_column("ohlcv_bars", col)

    op.drop_index(op.f("ix_instruments_isin"), table_name="instruments")
    for col in (
        "circuit_limit_pct",
        "fno_ban_active",
        "surveillance_tier",
        "index_memberships",
        "dhan_security_id",
        "angel_token",
        "upstox_instrument_key",
        "kite_token",
        "tick_size",
        "series",
        "bse_code",
    ):
        op.drop_column("instruments", col)
