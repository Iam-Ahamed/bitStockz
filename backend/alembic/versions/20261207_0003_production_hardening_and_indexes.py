"""Production schema hardening, composite indexes, signal lifecycle columns, and operational state tables.

Revision ID: 20261207_0003
Revises: 20261204_0002
Create Date: 2026-12-07
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261207_0003"
down_revision: Union[str, None] = "20261204_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Extend trading_signals with complete signal lifecycle metadata
    op.add_column("trading_signals", sa.Column("signal_id", sa.String(length=64), nullable=True))
    op.add_column("trading_signals", sa.Column("strategy_name", sa.String(length=80), nullable=True))
    op.add_column("trading_signals", sa.Column("signal_status", sa.String(length=24), server_default="ACTIVE", nullable=False))
    op.add_column("trading_signals", sa.Column("invalidation_condition", sa.Text(), nullable=True))
    op.add_column("trading_signals", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("trading_signals", sa.Column("entry_zone", sa.JSON(), server_default="{}", nullable=False))
    op.create_index(op.f("ix_trading_signals_signal_id"), "trading_signals", ["signal_id"], unique=False)

    # 2. Index cleanup & query performance composite indexes
    op.drop_index("ix_ohlcv_bars_lookup", table_name="ohlcv_bars")
    op.create_index("ix_india_intel_dataset_ingested", "india_market_intel_records", ["dataset_key", "ingested_at"], unique=False)
    op.create_index("ix_ml_model_sym_hor_active", "ml_model_records", ["symbol", "horizon", "is_active"], unique=False)

    # 3. Persistent user watchlists, screeners, paper trades, alerts, and MLOps predictions
    op.create_table(
        "watchlists",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_watchlists")),
    )
    op.create_table(
        "watchlist_items",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("watchlist_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("added_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["watchlist_id"], ["watchlists.id"], name=op.f("fk_watchlist_items_watchlist_id_watchlists"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_watchlist_items")),
        sa.UniqueConstraint("watchlist_id", "symbol", "exchange", name="uq_watchlist_item_sym_exch"),
    )
    op.create_index(op.f("ix_watchlist_items_watchlist_id"), "watchlist_items", ["watchlist_id"], unique=False)

    op.create_table(
        "saved_screeners",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("filters", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_saved_screeners")),
    )

    op.create_table(
        "paper_trades",
        sa.Column("trade_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("direction", sa.String(length=8), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("strategy_name", sa.String(length=80), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("stop_loss", sa.Float(), nullable=False),
        sa.Column("target_1", sa.Float(), nullable=False),
        sa.Column("target_2", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("exit_price", sa.Float(), nullable=True),
        sa.Column("exit_reason", sa.String(length=64), nullable=True),
        sa.Column("realized_pnl_inr", sa.Float(), nullable=False),
        sa.Column("realized_return_pct", sa.Float(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("trade_id", name=op.f("pk_paper_trades")),
    )
    op.create_index(op.f("ix_paper_trades_symbol"), "paper_trades", ["symbol"], unique=False)
    op.create_index("ix_paper_trades_status_opened", "paper_trades", ["status", "opened_at"], unique=False)

    op.create_table(
        "alert_preferences",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("in_app_enabled", sa.Boolean(), nullable=False),
        sa.Column("telegram_enabled", sa.Boolean(), nullable=False),
        sa.Column("telegram_bot_token", sa.Text(), nullable=False),
        sa.Column("telegram_chat_id", sa.String(length=64), nullable=False),
        sa.Column("email_enabled", sa.Boolean(), nullable=False),
        sa.Column("smtp_host", sa.String(length=128), nullable=False),
        sa.Column("smtp_port", sa.Integer(), nullable=False),
        sa.Column("smtp_user", sa.String(length=128), nullable=False),
        sa.Column("smtp_password", sa.Text(), nullable=False),
        sa.Column("email_to", sa.String(length=256), nullable=False),
        sa.Column("web_push_enabled", sa.Boolean(), nullable=False),
        sa.Column("web_push_webhook_url", sa.Text(), nullable=False),
        sa.Column("min_confidence", sa.Float(), nullable=False),
        sa.Column("enabled_event_types", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alert_preferences")),
    )

    op.create_table(
        "alert_events",
        sa.Column("alert_id", sa.String(length=64), nullable=False),
        sa.Column("event_type", sa.String(length=48), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("title", sa.String(length=180), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("acknowledged", sa.Boolean(), nullable=False),
        sa.Column("delivery", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("alert_id", name=op.f("pk_alert_events")),
    )
    op.create_index("ix_alert_events_created", "alert_events", ["created_at"], unique=False)
    op.create_index(op.f("ix_alert_events_event_type"), "alert_events", ["event_type"], unique=False)
    op.create_index(op.f("ix_alert_events_symbol"), "alert_events", ["symbol"], unique=False)

    op.create_table(
        "mlops_predictions",
        sa.Column("prediction_id", sa.String(length=64), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("predicted_direction", sa.String(length=8), nullable=False),
        sa.Column("predicted_prob", sa.Float(), nullable=False),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("regime", sa.String(length=32), nullable=False),
        sa.Column("strategy_name", sa.String(length=80), nullable=False),
        sa.Column("model_agreement", sa.Float(), nullable=False),
        sa.Column("horizon_bars", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("actual_return_pct", sa.Float(), nullable=True),
        sa.Column("actual_up", sa.Integer(), nullable=True),
        sa.Column("predicted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("prediction_id", name=op.f("pk_mlops_predictions")),
    )
    op.create_index("ix_mlops_pred_sym_status", "mlops_predictions", ["symbol", "horizon", "status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_mlops_pred_sym_status", table_name="mlops_predictions")
    op.drop_table("mlops_predictions")
    op.drop_index(op.f("ix_alert_events_symbol"), table_name="alert_events")
    op.drop_index(op.f("ix_alert_events_event_type"), table_name="alert_events")
    op.drop_index("ix_alert_events_created", table_name="alert_events")
    op.drop_table("alert_events")
    op.drop_table("alert_preferences")
    op.drop_index("ix_paper_trades_status_opened", table_name="paper_trades")
    op.drop_index(op.f("ix_paper_trades_symbol"), table_name="paper_trades")
    op.drop_table("paper_trades")
    op.drop_table("saved_screeners")
    op.drop_index(op.f("ix_watchlist_items_watchlist_id"), table_name="watchlist_items")
    op.drop_table("watchlist_items")
    op.drop_table("watchlists")
    op.drop_index("ix_ml_model_sym_hor_active", table_name="ml_model_records")
    op.drop_index("ix_india_intel_dataset_ingested", table_name="india_market_intel_records")
    op.create_index("ix_ohlcv_bars_lookup", "ohlcv_bars", ["instrument_id", "timeframe", "timestamp"], unique=False)
    op.drop_index(op.f("ix_trading_signals_signal_id"), table_name="trading_signals")
    for col in ("entry_zone", "expires_at", "invalidation_condition", "signal_status", "strategy_name", "signal_id"):
        op.drop_column("trading_signals", col)
