"""Corporate Action & Earnings / Results Exclusion Guard for Indian Equities."""

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.data_ingestion.nse_calendar import NSETradingCalendar

IST = ZoneInfo("Asia/Kolkata")
_DEFAULT_CALENDAR_PATH = Path(__file__).resolve().parent / "data" / "earnings_calendar.json"


class EventAndCorporateActionGuard:
    """Blocks directional entries inside earnings windows or unadjusted split/bonus price jumps."""

    def __init__(self, calendar_path: Optional[Path] = None) -> None:
        self.calendar_path = calendar_path or _DEFAULT_CALENDAR_PATH
        self._cache: Optional[Dict[str, List[str]]] = None

    def _load_earnings_map(self) -> Dict[str, List[str]]:
        if self._cache is not None:
            return self._cache
        if self.calendar_path.exists():
            try:
                raw = json.loads(self.calendar_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = {str(k).upper(): [str(d) for d in v] for k, v in raw.items() if isinstance(v, list)}
                    return self._cache
            except Exception:
                pass
        self._cache = {}
        return self._cache

    @staticmethod
    def _trading_days_apart(d1: date, d2: date) -> int:
        if d1 == d2:
            return 0
        lo, hi = (d1, d2) if d1 < d2 else (d2, d1)
        return max(0, NSETradingCalendar.count_trading_days_between(lo, hi) - 1)

    def evaluate(
        self,
        symbol: str,
        df: pd.DataFrame,
        earnings_dates: Optional[List[str]] = None,
        corporate_actions: Optional[List[Dict[str, Any]]] = None,
        reference_date: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Inspect earnings exclusion window (±3 trading days) and split/bonus discontinuities."""
        settings = get_settings()
        excl_days = int(settings.EARNINGS_EXCLUSION_WINDOW_DAYS)
        ca_days = int(settings.CORPORATE_ACTION_GUARD_DAYS)
        jump_th = float(settings.CORPORATE_ACTION_UNADJUSTED_JUMP_PCT)

        flags: List[str] = []
        sym_u = symbol.upper().replace(".NS", "").replace(".BO", "")

        if reference_date is not None:
            ref_date = reference_date
        elif df is not None and not df.empty:
            ts = df.index[-1]
            ref_date = ts.date() if hasattr(ts, "date") else datetime.now(tz=IST).date()
        else:
            ref_date = datetime.now(tz=IST).date()

        # 1. Earnings / quarterly results exclusion window (±EARNINGS_EXCLUSION_WINDOW_DAYS trading days)
        dates_to_check = list(earnings_dates or []) + list(self._load_earnings_map().get(sym_u, []))
        for ds in dates_to_check:
            try:
                ev_dt = date.fromisoformat(str(ds)[:10])
                dist = self._trading_days_apart(ref_date, ev_dt)
                if dist <= excl_days:
                    flags.append(f"EARNINGS_WINDOW_{ds} (±{excl_days}d)")
                    break
            except Exception:
                continue

        # 2. Scheduled / recorded Split / Bonus ex-date proximity
        for act in corporate_actions or []:
            act_type = str(act.get("action_type", "")).upper()
            if act_type not in ("SPLIT", "BONUS", "RIGHTS", "DIVIDEND_SPECIAL"):
                continue
            try:
                ex_dt = date.fromisoformat(str(act["ex_date"])[:10])
                dist = self._trading_days_apart(ref_date, ex_dt)
                if dist <= ca_days:
                    flags.append(f"CORPORATE_ACTION_{act_type}_{ex_dt} (±{ca_days}d)")
            except Exception:
                continue

        # 3. Unadjusted Split / Bonus overnight price jump anomaly on recent trailing bars
        if df is not None and len(df) >= 5 and "close" in df.columns:
            closes = pd.to_numeric(df["close"], errors="coerce").dropna()
            if len(closes) >= 2:
                tail = closes.tail(max(2, ca_days + 2))
                overnight_pct = (tail.pct_change().dropna() * 100.0).to_numpy(dtype=float)
                if len(overnight_pct) > 0:
                    # Common Indian split ratios (-50% for 1:2, -80% for 1:5, -90% for 1:10) or reverse jump
                    for r in overnight_pct[-ca_days:]:
                        if abs(r) >= jump_th:
                            flags.append(f"UNADJUSTED_SPLIT_BONUS_SUSPECT ({r:+.1f}% bar discontinuity)")
                            break

        return {
            "symbol": sym_u,
            "blocked": len(flags) > 0,
            "event_risk_flags": list(dict.fromkeys(flags)),
            "earnings_exclusion_days": excl_days,
            "corporate_action_guard_days": ca_days,
        }
