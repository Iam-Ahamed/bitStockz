"""Autonomous Quant Strategy Research Lab (Phase 3).

Research-only engine that proposes bounded hypotheses, runs strictly causal
backtests, validates challengers out-of-sample and tracks paper trading.

Safety contract
---------------
* Numerical results are always produced by deterministic Python; the LLM analyst
  never invents metrics.
* Nothing in this package mutates live trading config or places orders.
* Experiment records are immutable; lifecycle transitions are append-only events.
* Champion promotion requires predefined out-of-sample criteria *and* an explicit
  human approval call.
"""

RESEARCH_CODE_VERSION = "phase3-research-lab/1.0.0"

__all__ = ["RESEARCH_CODE_VERSION"]
