"""CLI Runner for Pooled Cross-Sectional ML Training (short_term & swing).

Usage (inside the backend container):
    PYTHONPATH=/app python scripts/train_pooled_models.py --horizons short_term,swing --universe NIFTY500 --days 540
"""

from __future__ import annotations

import argparse
import json

from app.engines.ml.pooled_trainer import PooledCrossSectionalTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pooled cross-sectional ML models for 1d horizons.")
    parser.add_argument("--horizons", type=str, default="short_term,swing", help="Comma-separated horizons.")
    parser.add_argument("--universe", type=str, default="NIFTY500", help="Universe preset (NIFTY300, NIFTY500).")
    parser.add_argument("--days", type=int, default=540, help="Calendar days lookback (default: 540).")
    parser.add_argument("--force", action="store_true", help="Force promotion even if OOF AUC gate is not met.")
    args = parser.parse_args()

    trainer = PooledCrossSectionalTrainer()
    results = []
    for h in [x.strip().lower() for x in args.horizons.split(",") if x.strip()]:
        res = trainer.train_and_promote(
            horizon=h,
            universe=args.universe,
            calendar_days=int(args.days),
            force_promote=bool(args.force),
        )
        results.append(res)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
