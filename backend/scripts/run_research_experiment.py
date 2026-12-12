r"""Reproducible Phase 3 Research Lab experiment.

Runs one bounded hypothesis end-to-end (train -> out-of-sample -> paper replay) on the
offline NSE bhavcopy archive, persists the immutable experiment record and writes a
human-readable report.  Research only: it never mutates live trading config, never
places orders and never promotes a champion (promotion needs an explicit approval call).

Usage (from ``backend/``)::

    .\.venv\Scripts\python.exe scripts/run_research_experiment.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.research_service import get_shared_research_service  # noqa: E402

DOCS = Path(os.environ.get("RESEARCH_DOCS_DIR", BACKEND_ROOT.parent / "docs"))
HYPOTHESES = ["momentum_ema_rsi", "breakout_donchian_volume"]
SYMBOLS = [
    "HDFCBANK", "RELIANCE", "ICICIBANK", "BSE", "BHARTIARTL", "INFY", "SBIN", "TCS",
    "ETERNAL", "AXISBANK", "BAJFINANCE", "KALYANKJIL", "MCX", "M&M", "GROWW", "LT",
    "NETWEB", "KOTAKBANK", "IDEA", "CUPID", "MARUTI", "DIXON", "PAYTM", "COFORGE",
    "ATHERENERG", "APOLLO", "SHRIRAMFIN", "TATASTEEL", "HINDALCO", "ADANIPOWER",
]


def main() -> int:
    settings = get_settings()
    service = get_shared_research_service()

    experiment_ids: list[str] = []
    for hid in HYPOTHESES:
        try:
            exp = service.run_experiment(hid, symbols=SYMBOLS, horizon=settings.RESEARCH_CYCLE_HORIZON)
            experiment_ids.append(exp["experiment_id"])
            print(
                f"[{hid}] {exp['status']:<10} oos_exp={exp['metrics_oos'].get('expectancy_pct'):+.2f}% "
                f"oos_trades={exp['metrics_oos'].get('trades')} "
                f"eligible={exp.get('promotion_check', {}).get('eligible')}"
            )
        except Exception as exc:  # report honestly, keep going
            print(f"[{hid}] FAILED: {exc}")

    overview = service.overview()
    report_md = service.report_text()
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "research_lab_report.md").write_text(report_md, encoding="utf-8")

    payload = {
        "generated_by": "scripts/run_research_experiment.py",
        "code_version": overview["model_health"]["code_version"],
        "hypotheses": HYPOTHESES,
        "symbols": SYMBOLS,
        "experiment_ids": experiment_ids,
        "champion": overview["champion"],
        "counts": overview["counts"],
        "leaderboard": overview["leaderboard"],
        "paper_monitor": overview["paper_monitor"],
        "model_health": overview["model_health"],
        "experiments": [service.get_experiment(eid) for eid in experiment_ids],
    }
    (DOCS / "research_lab_results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {DOCS / 'research_lab_report.md'}")
    print(f"Wrote {DOCS / 'research_lab_results.json'}")
    print(f"Champion: {(overview['champion'] or {}).get('experiment_id', 'NONE (retained live config)')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
