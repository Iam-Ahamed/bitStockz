import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { PaperTestView } from "../PaperTestView";

const baseProps = {
  portfolio: null,
  loadingPortfolio: false,
  onSelectStock: vi.fn(),
  onCreateWatchlist: vi.fn(),
  onAddStock: vi.fn(),
  onRemoveStock: vi.fn(),
  onClosePaperTrade: vi.fn(),
  onOpenManualTrade: vi.fn(),
};

describe("PaperTestView", () => {
  it("shows honest missing-data message and hides ₹10 lakh / zeros when no saved state exists", () => {
    render(
      <PaperTestView
        {...baseProps}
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
            universe: "NIFTY500",
            auto_trading_enabled: false,
            ml_enabled: false,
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
      />
    );

    expect(screen.getByText(/Paper-test data not available on this computer/i)).toBeInTheDocument();
    expect(screen.queryByText(/₹10\.00 lakh/)).not.toBeInTheDocument();
    expect(screen.queryByText(/0 \/ 90/)).not.toBeInTheDocument();
    expect(screen.getByText("NIFTY500 > SMA(200)")).toBeInTheDocument();
    expect(screen.getByText(/PROVISIONAL: paper testing only/i)).toBeInTheDocument();
  });

  it("shows days/90 and trades/30 when saved paper-test data exists and switches to Watchlists tab", () => {
    render(
      <PaperTestView
        {...baseProps}
        forwardTest={{
          status: "PROVISIONAL",
          current_capital_inr: 1040000,
          max_drawdown_pct: 1.8,
          profit_factor: 1.45,
          total_signals: 5,
          completed_trades: 3,
          open_positions_count: 2,
          pending_orders_count: 1,
          run_history: [{ date: "2026-12-26" }, { date: "2026-12-27" }],
          frozen_config: { version: "1.1.0", forward_test_duration_days: 90 },
        }}
      />
    );

    expect(screen.getByText("2 / 90")).toBeInTheDocument();
    expect(screen.getByText("3 / 30")).toBeInTheDocument();
    expect(screen.getByText("₹10.40 lakh")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: /Personal watchlists/i }));
    expect(screen.getByRole("tabpanel", { name: /Personal watchlists/i })).toBeInTheDocument();
  });
});
