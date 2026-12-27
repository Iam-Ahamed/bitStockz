import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MainDashboardView } from "../MainDashboardView";
import { sanitizeUiError } from "@/lib/format";
import type { DashboardSummaryResponse } from "@/types/market";

const mockDashboard: DashboardSummaryResponse = {
  overview: {
    ist_timestamp: "2026-12-27T15:30:00+05:30",
    market_status: "CLOSED",
    ict_killzone: "OUTSIDE_KILLZONE",
    regime: "SIDEWAYS_MARKET",
    volatility_annualized_pct: 14,
    india_vix: 13.4,
    india_vix_change_pct: -1.2,
    trend_strength_adx: 18,
    breadth_advancing_pct: 54,
    advance_decline_ratio: 1.17,
    risk_appetite_score: 52,
    notes: [],
    benchmarks: [{ symbol: "^NSEI", name: "NIFTY 50", last_price: 24500.5, change_pct: 0.42 }],
    sector_performance: [{ symbol: "^CNXIT", sector: "IT", last_price: 42000, change_pct: 1.1 }],
    india_datasets: [],
    failed_provider_warnings: [],
    freshness_status: "HISTORICAL_EOD",
    data_source: "yfinance",
    last_successful_update: "2026-12-27T15:30:00+05:30",
  },
  providers: [],
  top_bullish: [],
  top_bearish: [],
  short_term_signals: [],
  intraday_opportunities: [],
  swing_opportunities: [],
  unusual_volume_stocks: [],
  recent_alerts: [],
  generated_at_iso: "2026-12-27T10:00:00Z",
};

describe("MainDashboardView (Home)", () => {
  it("shows honest missing-data message and hides ₹10 lakh / zeros when paper-test state is empty", () => {
    render(
      <MainDashboardView
        dashboard={mockDashboard}
        forwardTest={{
          status: "PROVISIONAL",
          current_capital_inr: 1000000,
          total_signals: 0,
          completed_trades: 0,
          open_positions_count: 0,
          pending_orders_count: 0,
          run_history: [],
          frozen_config: {
            version: "1.1.0",
            strategy_id: "R_XSEC_RS_MONTHLY_V3",
            status: "PROVISIONAL",
            universe: "NIFTY500",
            auto_trading_enabled: false,
            forward_test_duration_days: 90,
            parameters: {
              rebalance_days: 21,
              top_n: 10,
              exit_rank: 15,
              lookback: 126,
              exit_on_bear: true,
              benchmark_filter: "NIFTY500 > SMA(200)",
              stock_filter: "close > SMA(200) AND close > SMA(50)",
              execution: "next_bar_open",
              cost_mode: "DELIVERY",
            },
          },
        }}
        loading={false}
        onSelectStock={vi.fn()}
        onNavigateTab={vi.fn()}
        onRefresh={vi.fn()}
      />
    );

    expect(screen.getAllByText(/Paper-test data not available on this computer/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/PROVISIONAL: paper testing only/i)).toBeInTheDocument();
    expect(screen.queryByText(/₹10\.00 lakh/)).not.toBeInTheDocument();
    expect(screen.queryByText(/0 \/ 90/)).not.toBeInTheDocument();
    // In default Simple mode, rules move off Home behind the "How this strategy works" link
    expect(screen.getByRole("button", { name: /How this strategy works/i })).toBeInTheDocument();
    expect(screen.queryByText("NIFTY500 > SMA(200)")).not.toBeInTheDocument();
  });

  it("shows days/90 and trades/30 progress when saved paper-test data exists", () => {
    render(
      <MainDashboardView
        dashboard={mockDashboard}
        forwardTest={{
          status: "PROVISIONAL",
          current_capital_inr: 1025000,
          max_drawdown_pct: 2.15,
          total_signals: 12,
          completed_trades: 4,
          open_positions_count: 3,
          pending_orders_count: 1,
          run_history: [{ date: "2026-12-26" }, { date: "2026-12-27" }],
          frozen_config: {
            version: "1.1.0",
            strategy_id: "R_XSEC_RS_MONTHLY_V3",
            status: "PROVISIONAL",
            forward_test_duration_days: 90,
          },
        }}
        loading={false}
        onSelectStock={vi.fn()}
        onNavigateTab={vi.fn()}
        onRefresh={vi.fn()}
      />
    );

    expect(screen.getByText("2 / 90")).toBeInTheDocument();
    expect(screen.getByText("4 / 30")).toBeInTheDocument();
    expect(screen.getByText("₹10.25 lakh")).toBeInTheDocument();
  });

  it("sanitizes raw PostgreSQL errors", () => {
    const raw =
      'OperationalError: (psycopg2.OperationalError) connection to server at "localhost" (::1), port 5432 failed: FATAL: password authentication failed for user "bitstockz_app"';
    const cleaned = sanitizeUiError(raw);
    expect(cleaned).not.toMatch(/psycopg|bitstockz_app|5432|password|OperationalError/i);
    expect(cleaned).toMatch(/local database isn't connected/i);
  });
});
