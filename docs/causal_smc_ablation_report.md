# Causal SMC Feature Block Ablation Report (M1)

## Purpose
Measure the out-of-sample impact of the 5-feature causal SMC block
(`causal_bos_flag`, `causal_choch_flag`, `causal_sweep_score`,
`causal_ob_proximity`, `causal_fvg_imbalance`) using purged time-series
cross-validation on the TRAIN/VAL slice only.

- **Script**: [`backend/scripts/ablate_causal_smc.py`](../backend/scripts/ablate_causal_smc.py)
- **Guardrails**: No model promotion, no registry writes, and no tuning or ablation on the held-out TEST slice.
- **Shipping features**: Unchanged by this report.

## Execution Status
Not yet executed in the current environment because `pandas` and the ML stack are not installed in the active system Python (`/usr/bin/pytest` failed with `ModuleNotFoundError: No module named 'pandas'`).

To run in the backend virtualenv or Docker container:
```bash
cd backend && python scripts/ablate_causal_smc.py --csv <path-to-ohlcv.csv> --horizon short_term
```

## Prior Evidence Reference
See [`docs/phase_2_roadmap.md`](./phase_2_roadmap.md) (§4 M1) for the previously recorded Phase-2 ablation numbers.
