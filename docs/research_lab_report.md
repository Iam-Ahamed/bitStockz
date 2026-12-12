# Research Lab Report

Generated: 2026-12-10T06:28:53.239749+00:00
Code version: phase3-research-lab/1.0.0

## Champion
- No champion promoted. The live configuration is unchanged.

## Experiments
- breakout_donchian_volume [REJECTED] rejected: OOS -1.83% / PF 0.21 / DD 1.97% (4 trades)
- momentum_ema_rsi [REJECTED] rejected: OOS -2.11% / PF 0.19 / DD 3.39% (7 trades)

## Paper monitor
PAPER_REPLAY = held-out forward-slice simulation through the causal engine. It is not live trading and is kept separate from production results.
- breakout_donchian_volume [REJECTED] PAPER_REPLAY: 17 trades, expectancy -2.39%, PF 0.23, target-first 41%, sufficient=no
- momentum_ema_rsi [REJECTED] PAPER_REPLAY: 42 trades, expectancy -0.01%, PF 0.96, target-first 76%, sufficient=yes
- Champion health: n/a — no champion promoted; live configuration retained

## Data & methodology constraints
- Dataset: 174052 EOD bars across 144 trading days (2026-05-12 → 2026-12-07).
- Chronological train → out-of-sample → paper replay split; parameter search is capped and performed on the train slice only.
- Short history limits walk-forward depth and out-of-sample trade counts; insufficient samples are reported, never padded or manufactured.

> Research only. No live orders, no automatic promotion, no profitability guarantee.