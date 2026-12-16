"""CLI Backfill Script for NSE UDiFF EOD Bhavcopy + MTO Delivery Data.

Usage (inside the backend container):
    PYTHONPATH=/app python scripts/backfill_bhavcopy.py --days 540 --universe NIFTY500 --workers 8
"""

from __future__ import annotations

import argparse
import json

from app.core.logging import get_logger
from app.engines.data_ingestion.bhavcopy_sync import get_shared_bhavcopy_store
from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine
from app.engines.screener.eligibility import StockEligibilityFilter

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill NSE UDiFF Bhavcopy + MTO delivery into local SQLite.")
    parser.add_argument("--days", type=int, default=540, help="Calendar days to backfill (default: 540 ~ 18 months).")
    parser.add_argument("--universe", type=str, default="NIFTY500", help="Universe preset (NIFTY500, NIFTY200, ALL).")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers.")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite already-synced trade dates.")
    args = parser.parse_args()

    allowed_symbols = None
    if args.universe.upper() != "ALL":
        eng = get_shared_data_engine()
        selected = StockEligibilityFilter.select_universe(
            registry=eng.registry,
            universe_preset=args.universe.upper(),
        )
        allowed_symbols = {c.symbol.upper() for c in selected}

    store = get_shared_bhavcopy_store()
    summary = store.sync_recent_days(
        calendar_days=max(1, int(args.days)),
        max_workers=max(1, int(args.workers)),
        allowed_symbols=allowed_symbols,
        force_refresh=bool(args.force),
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
