"""Initial database schema with optional TimescaleDB hypertable activation.

Revision ID: 20261204_0001
Revises:
Create Date: 2026-12-04
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261204_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "instruments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("yahoo_symbol", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("exchange", sa.String(length=10), nullable=False),
        sa.Column("sector", sa.String(length=80), nullable=True),
        sa.Column("instrument_type", sa.String(length=20), nullable=False),
        sa.Column("isin", sa.String(length=20), nullable=True),
        sa.Column("lot_size", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_instruments")),
        sa.UniqueConstraint("symbol", "exchange", name="uq_instruments_symbol_exchange"),
        sa.UniqueConstraint("yahoo_symbol", name=op.f("uq_instruments_yahoo_symbol")),
    )
    op.create_index(op.f("ix_instruments_symbol"), "instruments", ["symbol"], unique=False)

    op.create_table(
        "ohlcv_bars",
        sa.Column("instrument_id", sa.Integer(), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("open", sa.Float(), nullable=False),
        sa.Column("high", sa.Float(), nullable=False),
        sa.Column("low", sa.Float(), nullable=False),
        sa.Column("close", sa.Float(), nullable=False),
        sa.Column("volume", sa.BigInteger(), nullable=False),
        sa.Column("vwap", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["instrument_id"], ["instruments.id"], name=op.f("fk_ohlcv_bars_instrument_id_instruments"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("instrument_id", "timeframe", "timestamp", name=op.f("pk_ohlcv_bars")),
    )
    op.create_index("ix_ohlcv_bars_lookup", "ohlcv_bars", ["instrument_id", "timeframe", "timestamp"], unique=False)

    # Enable TimescaleDB hypertable if the extension is installed on this PostgreSQL server
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'timescaledb') THEN
                CREATE EXTENSION IF NOT EXISTS timescaledb;
                PERFORM create_hypertable('ohlcv_bars', 'timestamp', if_not_exists => TRUE);
            END IF;
        END $$;
        """
    )

    op.create_table(
        "trading_signals",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("instrument_id", sa.Integer(), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("action", sa.String(length=8), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("composite_score", sa.Float(), nullable=False),
        sa.Column("ml_probability", sa.Float(), nullable=True),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("stop_loss", sa.Float(), nullable=True),
        sa.Column("target_1", sa.Float(), nullable=True),
        sa.Column("target_2", sa.Float(), nullable=True),
        sa.Column("risk_reward_ratio", sa.Float(), nullable=True),
        sa.Column("expected_return_pct", sa.Float(), nullable=True),
        sa.Column("suggested_position_qty", sa.Integer(), nullable=False),
        sa.Column("regime", sa.String(length=32), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("component_scores", sa.JSON(), nullable=False),
        sa.Column("shap_drivers", sa.JSON(), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["instrument_id"], ["instruments.id"], name=op.f("fk_trading_signals_instrument_id_instruments"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_trading_signals")),
    )
    op.create_index(op.f("ix_trading_signals_generated_at"), "trading_signals", ["generated_at"], unique=False)
    op.create_index(op.f("ix_trading_signals_instrument_id"), "trading_signals", ["instrument_id"], unique=False)
    op.create_index("ix_signals_instrument_horizon", "trading_signals", ["instrument_id", "horizon", "generated_at"], unique=False)

    op.create_table(
        "market_regime_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("benchmark_symbol", sa.String(length=32), nullable=False),
        sa.Column("regime", sa.String(length=32), nullable=False),
        sa.Column("volatility_annualized_pct", sa.Float(), nullable=False),
        sa.Column("trend_strength_adx", sa.Float(), nullable=False),
        sa.Column("breadth_advancing_pct", sa.Float(), nullable=False),
        sa.Column("risk_appetite_score", sa.Float(), nullable=False),
        sa.Column("diagnostics", sa.JSON(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_market_regime_snapshots")),
    )
    op.create_index(op.f("ix_market_regime_snapshots_benchmark_symbol"), "market_regime_snapshots", ["benchmark_symbol"], unique=False)
    op.create_index(op.f("ix_market_regime_snapshots_captured_at"), "market_regime_snapshots", ["captured_at"], unique=False)

    op.create_table(
        "ml_model_records",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("algorithm", sa.String(length=32), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("train_samples", sa.Integer(), nullable=False),
        sa.Column("validation_accuracy", sa.Float(), nullable=False),
        sa.Column("validation_roc_auc", sa.Float(), nullable=False),
        sa.Column("brier_score", sa.Float(), nullable=False),
        sa.Column("drift_psi", sa.Float(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("feature_importance", sa.JSON(), nullable=False),
        sa.Column("hyperparameters", sa.JSON(), nullable=False),
        sa.Column("trained_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ml_model_records")),
    )
    op.create_index(op.f("ix_ml_model_records_model_name"), "ml_model_records", ["model_name"], unique=False)
    op.create_index(op.f("ix_ml_model_records_symbol"), "ml_model_records", ["symbol"], unique=False)

    op.create_table(
        "backtest_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("strategy_name", sa.String(length=64), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("horizon", sa.String(length=24), nullable=False),
        sa.Column("initial_capital", sa.Float(), nullable=False),
        sa.Column("final_capital", sa.Float(), nullable=False),
        sa.Column("total_return_pct", sa.Float(), nullable=False),
        sa.Column("sharpe_ratio", sa.Float(), nullable=False),
        sa.Column("max_drawdown_pct", sa.Float(), nullable=False),
        sa.Column("win_rate_pct", sa.Float(), nullable=False),
        sa.Column("profit_factor", sa.Float(), nullable=False),
        sa.Column("total_trades", sa.Integer(), nullable=False),
        sa.Column("parameters", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_backtest_runs")),
    )
    op.create_index(op.f("ix_backtest_runs_symbol"), "backtest_runs", ["symbol"], unique=False)

    op.create_table(
        "backtest_trades",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("side", sa.String(length=8), nullable=False),
        sa.Column("entry_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("exit_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("entry_price", sa.Float(), nullable=False),
        sa.Column("exit_price", sa.Float(), nullable=True),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("pnl", sa.Float(), nullable=False),
        sa.Column("return_pct", sa.Float(), nullable=False),
        sa.Column("exit_reason", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["backtest_runs.id"], name=op.f("fk_backtest_trades_run_id_backtest_runs"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_backtest_trades")),
    )
    op.create_index(op.f("ix_backtest_trades_run_id"), "backtest_trades", ["run_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_backtest_trades_run_id"), table_name="backtest_trades")
    op.drop_table("backtest_trades")
    op.drop_index(op.f("ix_backtest_runs_symbol"), table_name="backtest_runs")
    op.drop_table("backtest_runs")
    op.drop_index(op.f("ix_ml_model_records_symbol"), table_name="ml_model_records")
    op.drop_index(op.f("ix_ml_model_records_model_name"), table_name="ml_model_records")
    op.drop_table("ml_model_records")
    op.drop_index(op.f("ix_market_regime_snapshots_captured_at"), table_name="market_regime_snapshots")
    op.drop_index(op.f("ix_market_regime_snapshots_benchmark_symbol"), table_name="market_regime_snapshots")
    op.drop_table("market_regime_snapshots")
    op.drop_index("ix_signals_instrument_horizon", table_name="trading_signals")
    op.drop_index(op.f("ix_trading_signals_instrument_id"), table_name="trading_signals")
    op.drop_index(op.f("ix_trading_signals_generated_at"), table_name="trading_signals")
    op.drop_table("trading_signals")
    op.drop_index("ix_ohlcv_bars_lookup", table_name="ohlcv_bars")
    op.drop_table("ohlcv_bars")
    op.drop_index(op.f("ix_instruments_symbol"), table_name="instruments")
    op.drop_table("instruments")
