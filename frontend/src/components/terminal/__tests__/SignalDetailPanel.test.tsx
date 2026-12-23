import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SignalDetailPanel } from "../SignalDetailPanel";
import type { SignalOut } from "@/types/market";

const baseSignal: SignalOut = {
  symbol: "RELIANCE",
  exchange: "NSE",
  horizon: "short_term",
  timeframe: "1d",
  action: "WAIT",
  strategy_id: "STRAT_A",
  strategy_name: "STRAT_A",
  confidence_score: 65,
  composite_score: 30,
  ml_probability: 0.42,
  regime: "WEAK_BULLISH_TREND",
  risk_plan: {
    approved: true,
    entry_price: 2500,
    stop_loss: 2450,
    target_1: 2600,
    target_2: 2650,
    target_3: 2700,
    risk_reward_ratio: 2.0,
    expected_return_pct: 4.0,
    risk_pct_to_stop: 2.0,
    max_loss_inr: 200,
    suggested_quantity: 4,
    capital_allocated_inr: 10000,
    strategy_id: "STRAT_A",
    entry_zone: [2495, 2505],
    risk_warnings: [],
    rejection_reason: null,
  },
  rationale: ["Technical momentum positive"],
  component_scores: { technical: 60 },
  shap_drivers: {},
  generated_at: "2026-12-23T10:00:00Z",
};

describe("SignalDetailPanel when production_ready=false", () => {
  it("hides all ML probabilities and base rate when production_ready is false", () => {
    render(
      <SignalDetailPanel
        signal={baseSignal}
        smc={null}
        ict={null}
        loading={false}
        mlPrediction={{
          status: "not_production_ready",
          production_ready: false,
          readiness_reason: "OOF AUC below gate",
          bullish_probability: 0.3607,
          bearish_probability: 0.6393,
          positive_rate: 0.4079,
        }}
      />
    );

    expect(screen.getByText("AI NOT READY")).toBeInTheDocument();
    expect(screen.queryByText(/36\.1%/)).not.toBeInTheDocument();
    expect(screen.queryByText(/63\.9%/)).not.toBeInTheDocument();
    expect(screen.queryByText(/40\.8%/)).not.toBeInTheDocument();
    expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(5);
  });
});
