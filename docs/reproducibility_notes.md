# Research Reproducibility Notes

## Fixed Seeds Across ML Ensembles
All tabular, meta-label, pooled, and sequence ML models in `backend/app/engines/ml/` are seeded:
- **Tabular & Meta models** (`models_tabular.py`, `models_meta.py`, `pooled_trainer.py`, `predictor.py`): `random_state=42` (LightGBM, XGBoost, LogisticRegression, GradientBoostingRegressor) and `random_seed=42` (CatBoost).
- **Sequence models** (`models_sequence.py`): `torch.manual_seed(42)`.
- **Bootstrap & walk-forward splits** (`edge_discovery.py`, `phase2_validation.py`): `BOOTSTRAP_SEED=7`, `SEED=11`, deterministic chronological `TimeSeriesSplit`.

## Remaining Sources of Nondeterminism
1. **Multi-threaded tree construction & BLAS**: LightGBM, XGBoost, CatBoost, and PyTorch CPU kernels with `n_jobs > 1` or multi-threaded OpenMP/BLAS reductions can exhibit minor floating-point order differences across runs or CPU architectures.
2. **External market data revisions**: Re-fetching OHLCV from Yahoo Finance or broker APIs can shift bar counts or adjusted closes; candidate caches now store an `ohlcv_snapshot_hash` verified by `--reuse`.
