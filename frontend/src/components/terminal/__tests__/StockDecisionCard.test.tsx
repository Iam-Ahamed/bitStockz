import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { StockDecisionCard } from "../StockDecisionCard";
import type { SignalOut } from "@/types/market";

const sampleSignal: SignalOut = {
  symbol: "TCS",
  exchange: "NSE",
  horizon: "short_term",
  timeframe: "1d",
  action: "WAIT",
  strategy_id: "STRAT_A",
  strategy_name: "ST_EMA20_PULLBACK",
  confidence_score: 50,
  composite_score: 20,
  ml_probability: null,
  regime: "SIDEWAYS_MARKET",
  risk_plan: {
    approved: false,
    entry_price: 0,
    stop_loss: 0,
    target_1: 0,
    target_2: 0,
    target_3: 0,
    risk_reward_ratio: 0,
    expected_return_pct: 0,
    risk_pct_to_stop: 0,
    max_loss_inr: 0,
    suggested_quantity: 0,
    capital_allocated_inr: 0,
    strategy_id: "STRAT_A",
    entry_zone: [],
    risk_warnings: [],
    rejection_reason: "Price below trend filter",
  },
  rationale: ["Waiting for clearer volume confirmation"],
  blocking_reasons: ["Price is below the 50-day average"],
  component_scores: {},
  shap_drivers: {},
  generated_at: "2026-12-27T10:00:00Z",
};

describe("StockDecisionCard", () => {
  it("shows honest V3 unavailable message and separates unvalidated older check", () => {
    render(
      <StockDecisionCard
        symbol="TCS"
        exchange="NSE"
        signal={sampleSignal}
        forwardTest={{
          frozen_config: { strategy_id: "R_XSEC_RS_MONTHLY_V3", version: "1.1.0" },
        }}
        loading={false}
      />
    );

    expect(screen.getByText(/V3 pick data isn't available on this computer/i)).toBeInTheDocument();
    expect(screen.getByText("PROVISIONAL")).toBeInTheDocument();
    expect(screen.getByText("Unvalidated")).toBeInTheDocument();
    expect(screen.getByText(/Why it wasn't picked/i)).toBeInTheDocument();
    expect(screen.getByText(/Price is below the 50-day average/i)).toBeInTheDocument();
    // Should not show stop-loss/target/loss when they are 0/missing
    expect(screen.queryByText("Stop-loss")).not.toBeInTheDocument();
    expect(screen.queryByText("Target")).not.toBeInTheDocument();
    expect(screen.queryByText(/Possible loss/i)).not.toBeInTheDocument();
  });
});
