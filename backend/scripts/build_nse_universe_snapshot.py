"""Build a verified Top-1300 NSE Equity Universe snapshot from official NSE CSV/Bhavcopy archives.

Run on demand to refresh `backend/app/engines/data_ingestion/data/nse_top1300.json`:
    python -m scripts.build_nse_universe_snapshot
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Set

import httpx

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "*/*",
}

EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"

INDEX_CSVS: Dict[str, str] = {
    "NIFTY50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "NIFTYNEXT50": "https://nsearchives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "NIFTY100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "NIFTY200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "NIFTY500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "NIFTYMIDCAP150": "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "NIFTYSMALLCAP250": "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    "BANKNIFTY": "https://nsearchives.nseindia.com/content/indices/ind_niftybanklist.csv",
    "NIFTYIT": "https://nsearchives.nseindia.com/content/indices/ind_niftyitlist.csv",
    "NIFTYAUTO": "https://nsearchives.nseindia.com/content/indices/ind_niftyautolist.csv",
    "NIFTYPHARMA": "https://nsearchives.nseindia.com/content/indices/ind_niftypharmalist.csv",
    "NIFTYFINSERVICE": "https://nsearchives.nseindia.com/content/indices/ind_niftyfinancelist.csv",
    "NIFTYFMCG": "https://nsearchives.nseindia.com/content/indices/ind_niftyfmcglist.csv",
    "NIFTYMETAL": "https://nsearchives.nseindia.com/content/indices/ind_niftymetallist.csv",
}

INDUSTRY_SECTOR_MAP: Dict[str, str] = {
    "Information Technology": "IT",
    "Financial Services": "Financial Services",
    "Automobile and Auto Components": "Auto",
    "Fast Moving Consumer Goods": "FMCG",
    "Healthcare": "Pharma",
    "Oil Gas & Consumable Fuels": "Energy",
    "Metals & Mining": "Metals",
    "Capital Goods": "Capital Goods",
    "Telecommunication": "Telecom",
    "Construction": "Infrastructure",
    "Power": "Energy",
    "Consumer Durables": "Consumer Durables",
    "Consumer Services": "Retail",
    "Chemicals": "Chemicals",
    "Realty": "Realty",
    "Media Entertainment & Publication": "Media",
    "Services": "Services",
    "Textiles": "Textiles",
    "Forest Materials": "Materials",
    "Construction Materials": "Infrastructure",
}


def _fetch_latest_bhavcopy_turnover(client: httpx.Client) -> Dict[str, float]:
    """Walk recent days backwards until latest NSE UDiFF Bhavcopy ZIP is found."""
    today = datetime.now()
    for offset in range(0, 10):
        dt = (today - timedelta(days=offset)).strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{dt}_F_0000.csv.zip"
        try:
            resp = client.get(url, timeout=15)
            if resp.status_code != 200 or len(resp.content) < 5000:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    continue
                text = zf.read(csv_names[0]).decode("utf-8", errors="replace")
            turnover: Dict[str, float] = {}
            for row in csv.DictReader(io.StringIO(text)):
                if (row.get("SctySrs") or "").strip() != "EQ":
                    continue
                sym = (row.get("TckrSymb") or "").strip().upper()
                if not sym:
                    continue
                try:
                    val = float(row.get("TtlTrfVal") or 0.0)
                except ValueError:
                    val = 0.0
                turnover[sym] = max(turnover.get(sym, 0.0), val)
            if turnover:
                print(f"Loaded Bhavcopy turnover for {len(turnover)} EQ symbols (date={dt})")
                return turnover
        except Exception:
            continue
    return {}


def build_snapshot(target_count: int = 1300) -> Path:
    out_path = Path(__file__).resolve().parents[1] / "app" / "engines" / "data_ingestion" / "data" / "nse_top1300.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(headers=NSE_HEADERS, follow_redirects=True) as client:
        eq_resp = client.get(EQUITY_L_URL, timeout=20)
        eq_resp.raise_for_status()

        index_memberships: Dict[str, Set[str]] = {}
        symbol_industry: Dict[str, str] = {}

        for idx_name, url in INDEX_CSVS.items():
            try:
                ir = client.get(url, timeout=15)
                if ir.status_code != 200:
                    continue
                for row in csv.DictReader(io.StringIO(ir.text)):
                    sym = (row.get("Symbol") or "").strip().upper()
                    if not sym:
                        continue
                    index_memberships.setdefault(sym, set()).add(idx_name)
                    ind = (row.get("Industry") or "").strip()
                    if ind and sym not in symbol_industry:
                        symbol_industry[sym] = INDUSTRY_SECTOR_MAP.get(ind, ind)
            except Exception as exc:
                print(f"Warn: failed {idx_name}: {exc}")

        turnover = _fetch_latest_bhavcopy_turnover(client)

        rows = list(csv.DictReader(io.StringIO(eq_resp.text)))
        candidates: List[Dict[str, object]] = []
        for row in rows:
            # Header columns in NSE EQUITY_L.csv have leading spaces on several fields
            norm = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if norm.get("SERIES") != "EQ":
                continue
            sym = norm.get("SYMBOL", "").upper()
            if not sym:
                continue
            memberships = sorted(index_memberships.get(sym, set()))
            if "NIFTY50" in memberships or "NIFTY100" in memberships or "NIFTYNEXT50" in memberships:
                cap_tier = "LARGE_CAP"
            elif "NIFTYMIDCAP150" in memberships or "NIFTY200" in memberships:
                cap_tier = "MID_CAP"
            else:
                cap_tier = "SMALL_CAP"

            sector = symbol_industry.get(sym, "Equities")
            if "BANKNIFTY" in memberships:
                sector = "Banking"

            priority_tier = 2 if memberships else (1 if turnover.get(sym, 0.0) > 0 else 0)
            candidates.append(
                {
                    "symbol": sym,
                    "yahoo_symbol": f"{sym}.NS",
                    "name": norm.get("NAME OF COMPANY") or sym,
                    "exchange": "NSE",
                    "sector": sector,
                    "isin": norm.get("ISIN NUMBER") or None,
                    "series": "EQ",
                    "lot_size": int(float(norm.get("MARKET LOT") or 1)),
                    "tick_size": 0.05,
                    "index_memberships": memberships,
                    "market_cap_tier": cap_tier,
                    "_score": (priority_tier, turnover.get(sym, 0.0)),
                }
            )

        candidates.sort(key=lambda item: item["_score"], reverse=True)  # type: ignore[arg-type]
        selected = candidates[:target_count]
        for item in selected:
            item.pop("_score", None)

    out_path.write_text(json.dumps(selected, indent=None, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(selected)} NSE EQ equities to {out_path}")
    return out_path


if __name__ == "__main__":
    build_snapshot(1300)
