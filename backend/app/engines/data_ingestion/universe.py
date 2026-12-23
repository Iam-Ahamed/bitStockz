"""Dynamic Indian Stock Universe Master covering NSE, BSE, Broad & Sectoral Indices."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class UniverseInstrument:
    """Comprehensive Indian exchange instrument descriptor."""

    symbol: str
    yahoo_symbol: str
    name: str
    exchange: str
    sector: str
    instrument_type: str = "EQUITY"
    isin: Optional[str] = None
    bse_code: Optional[str] = None
    series: str = "EQ"
    lot_size: int = 1
    tick_size: float = 0.05
    index_memberships: tuple[str, ...] = ()
    kite_token: Optional[str] = None
    upstox_instrument_key: Optional[str] = None
    angel_token: Optional[str] = None
    dhan_security_id: Optional[str] = None
    surveillance_tier: str = "NONE"
    fno_ban_active: bool = False
    circuit_limit_pct: Optional[float] = None
    market_cap_tier: str = "LARGE_CAP"  # LARGE_CAP | MID_CAP | SMALL_CAP
    is_suspended: bool = False


def _default_upstox_key(exchange: str, instrument_type: str, isin: Optional[str]) -> Optional[str]:
    """Derive Upstox v3 equity instrument_key from exchange and ISIN when not explicitly set."""
    if instrument_type == "EQUITY" and isin:
        seg = "BSE_EQ" if (exchange or "NSE").strip().upper() == "BSE" else "NSE_EQ"
        return f"{seg}|{isin.strip()}"
    return None


# Broad, Midcap, Smallcap, Volatility & Sectoral Indian Indices
INDIAN_INDICES: List[UniverseInstrument] = [
    UniverseInstrument("NIFTY50", "^NSEI", "NIFTY 50", "NSE", "Broad Index", "INDEX", index_memberships=("BENCHMARK",), upstox_instrument_key="NSE_INDEX|Nifty 50"),
    UniverseInstrument("NIFTYNEXT50", "^NSMIDCP", "NIFTY Next 50", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",), upstox_instrument_key="NSE_INDEX|Nifty Next 50"),
    UniverseInstrument("NIFTY100", "^CNX100", "NIFTY 100", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",), upstox_instrument_key="NSE_INDEX|Nifty 100"),
    UniverseInstrument("NIFTY200", "^CNX200", "NIFTY 200", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",), upstox_instrument_key="NSE_INDEX|Nifty 200"),
    UniverseInstrument("NIFTY500", "^CRSLDX", "NIFTY 500", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",), upstox_instrument_key="NSE_INDEX|Nifty 500"),
    UniverseInstrument("NIFTYMIDCAP150", "NIFTYMIDCAP150.NS", "NIFTY Midcap 150", "NSE", "Midcap Index", "INDEX", index_memberships=("MIDCAP",), upstox_instrument_key="NSE_INDEX|NIFTY MIDCAP 150"),
    UniverseInstrument("NIFTYSMALLCAP250", "NIFTYSMLCAP250.NS", "NIFTY Smallcap 250", "NSE", "Smallcap Index", "INDEX", index_memberships=("SMALLCAP",), upstox_instrument_key="NSE_INDEX|NIFTY SMLCAP 250"),
    UniverseInstrument("BANKNIFTY", "^NSEBANK", "NIFTY Bank", "NSE", "Banking Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty Bank"),
    UniverseInstrument("NIFTYIT", "^CNXIT", "NIFTY IT", "NSE", "IT Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty IT"),
    UniverseInstrument("NIFTYAUTO", "^CNXAUTO", "NIFTY Auto", "NSE", "Auto Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty Auto"),
    UniverseInstrument("NIFTYPHARMA", "^CNXPHARMA", "NIFTY Pharma", "NSE", "Pharma Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty Pharma"),
    UniverseInstrument("NIFTYFINSERVICE", "^CNXFIN", "NIFTY Financial Services", "NSE", "Financials Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty Fin Service"),
    UniverseInstrument("NIFTYFMCG", "^CNXFMCG", "NIFTY FMCG", "NSE", "FMCG Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty FMCG"),
    UniverseInstrument("NIFTYMETAL", "^CNXMETAL", "NIFTY Metal", "NSE", "Metals Index", "INDEX", index_memberships=("SECTORAL",), upstox_instrument_key="NSE_INDEX|Nifty Metal"),
    UniverseInstrument("INDIAVIX", "^INDIAVIX", "India VIX Volatility Index", "NSE", "Volatility", "INDEX", index_memberships=("VOLATILITY",), upstox_instrument_key="NSE_INDEX|India VIX"),
    UniverseInstrument("SENSEX", "^BSESN", "BSE SENSEX", "BSE", "Broad Index", "INDEX", index_memberships=("BENCHMARK",), upstox_instrument_key="BSE_INDEX|SENSEX"),
]

# Core liquid NSE + BSE equities spanning NIFTY50, NIFTY Next 50, Midcap 150 & Smallcap
INDIAN_EQUITIES: List[UniverseInstrument] = [
    UniverseInstrument("RELIANCE", "RELIANCE.NS", "Reliance Industries Ltd", "NSE", "Energy", isin="INE002A01018", bse_code="500325", index_memberships=("NIFTY50", "NIFTY100", "NIFTY200", "NIFTY500")),
    UniverseInstrument("TCS", "TCS.NS", "Tata Consultancy Services Ltd", "NSE", "IT", isin="INE467B01029", bse_code="532540", index_memberships=("NIFTY50", "NIFTY100", "NIFTYIT", "NIFTY500")),
    UniverseInstrument("HDFCBANK", "HDFCBANK.NS", "HDFC Bank Ltd", "NSE", "Banking", isin="INE040A01034", bse_code="500180", index_memberships=("NIFTY50", "BANKNIFTY", "NIFTYFINSERVICE", "NIFTY500")),
    UniverseInstrument("ICICIBANK", "ICICIBANK.NS", "ICICI Bank Ltd", "NSE", "Banking", isin="INE090A01021", bse_code="532174", index_memberships=("NIFTY50", "BANKNIFTY", "NIFTYFINSERVICE", "NIFTY500")),
    UniverseInstrument("INFY", "INFY.NS", "Infosys Ltd", "NSE", "IT", isin="INE009A01021", bse_code="500209", index_memberships=("NIFTY50", "NIFTYIT", "NIFTY500")),
    UniverseInstrument("SBIN", "SBIN.NS", "State Bank of India", "NSE", "Banking", isin="INE062A01020", bse_code="500112", index_memberships=("NIFTY50", "BANKNIFTY", "NIFTYFINSERVICE", "NIFTY500")),
    UniverseInstrument("BHARTIARTL", "BHARTIARTL.NS", "Bharti Airtel Ltd", "NSE", "Telecom", isin="INE397D01024", bse_code="532454", index_memberships=("NIFTY50", "NIFTY100", "NIFTY500")),
    UniverseInstrument("ITC", "ITC.NS", "ITC Ltd", "NSE", "FMCG", isin="INE154A01025", bse_code="500875", index_memberships=("NIFTY50", "NIFTYFMCG", "NIFTY500")),
    UniverseInstrument("LT", "LT.NS", "Larsen & Toubro Ltd", "NSE", "Infrastructure", isin="INE018A01030", bse_code="500510", index_memberships=("NIFTY50", "NIFTY100", "NIFTY500")),
    UniverseInstrument("AXISBANK", "AXISBANK.NS", "Axis Bank Ltd", "NSE", "Banking", isin="INE238A01034", bse_code="532215", index_memberships=("NIFTY50", "BANKNIFTY", "NIFTY500")),
    UniverseInstrument("KOTAKBANK", "KOTAKBANK.NS", "Kotak Mahindra Bank Ltd", "NSE", "Banking", isin="INE237A01028", bse_code="500247", index_memberships=("NIFTY50", "BANKNIFTY", "NIFTYFINSERVICE")),
    UniverseInstrument("SUNPHARMA", "SUNPHARMA.NS", "Sun Pharmaceutical Industries Ltd", "NSE", "Pharma", isin="INE044A01036", bse_code="524715", index_memberships=("NIFTY50", "NIFTYPHARMA", "NIFTY500")),
    UniverseInstrument("TMPV", "TMPV.NS", "Tata Motors Passenger Vehicles Ltd", "NSE", "Auto", isin="INE155A01022", bse_code="500570", index_memberships=("NIFTY50", "NIFTYAUTO", "NIFTY500")),
    UniverseInstrument("MARUTI", "MARUTI.NS", "Maruti Suzuki India Ltd", "NSE", "Auto", isin="INE585B01010", bse_code="532500", index_memberships=("NIFTY50", "NIFTYAUTO", "NIFTY500")),
    UniverseInstrument("BAJFINANCE", "BAJFINANCE.NS", "Bajaj Finance Ltd", "NSE", "Financial Services", isin="INE296A01024", bse_code="500034", index_memberships=("NIFTY50", "NIFTYFINSERVICE", "NIFTY500")),
    UniverseInstrument("HAL", "HAL.NS", "Hindustan Aeronautics Ltd", "NSE", "Defence", isin="INE066F01020", bse_code="541154", index_memberships=("NIFTYNEXT50", "NIFTY100", "NIFTY200", "NIFTY500"), market_cap_tier="LARGE_CAP"),
    UniverseInstrument("TRENT", "TRENT.NS", "Trent Ltd", "NSE", "Retail", isin="INE849A01020", bse_code="500251", index_memberships=("NIFTY50", "NIFTY100", "NIFTY500"), market_cap_tier="LARGE_CAP"),
    UniverseInstrument("PERSISTENT", "PERSISTENT.NS", "Persistent Systems Ltd", "NSE", "IT", isin="INE262H01021", bse_code="533179", index_memberships=("NIFTYMIDCAP150", "NIFTYIT", "NIFTY500"), market_cap_tier="MID_CAP"),
    UniverseInstrument("KPITTECH", "KPITTECH.NS", "KPIT Technologies Ltd", "NSE", "IT", isin="INE04I401011", bse_code="542651", index_memberships=("NIFTYMIDCAP150", "NIFTY500"), market_cap_tier="MID_CAP"),
    UniverseInstrument("CDSL", "CDSL.NS", "Central Depository Services (India) Ltd", "NSE", "Financial Services", isin="INE736A01011", index_memberships=("NIFTYMIDCAP150", "NIFTY500"), market_cap_tier="MID_CAP"),
    UniverseInstrument("KEI", "KEI.NS", "KEI Industries Ltd", "NSE", "Capital Goods", isin="INE878B01027", index_memberships=("NIFTYSMALLCAP250", "NIFTY500"), market_cap_tier="SMALL_CAP"),
    UniverseInstrument("RELIANCE", "RELIANCE.BO", "Reliance Industries Ltd (BSE)", "BSE", "Energy", isin="INE002A01018", bse_code="500325", index_memberships=("SENSEX",), market_cap_tier="LARGE_CAP"),
    UniverseInstrument("TCS", "TCS.BO", "Tata Consultancy Services Ltd (BSE)", "BSE", "IT", isin="INE467B01029", bse_code="532540", index_memberships=("SENSEX",), market_cap_tier="LARGE_CAP"),
    UniverseInstrument("HDFCBANK", "HDFCBANK.BO", "HDFC Bank Ltd (BSE)", "BSE", "Banking", isin="INE040A01034", bse_code="500180", index_memberships=("SENSEX",), market_cap_tier="LARGE_CAP"),
    UniverseInstrument("INFY", "INFY.BO", "Infosys Ltd (BSE)", "BSE", "IT", isin="INE009A01021", bse_code="500209", index_memberships=("SENSEX",), market_cap_tier="LARGE_CAP"),
]

def _default_upstox_key(
    exchange: str,
    instrument_type: str,
    isin: Optional[str],
    existing: Optional[str] = None,
) -> Optional[str]:
    if existing:
        return existing
    if instrument_type == "EQUITY" and isin:
        prefix = "BSE_EQ" if exchange.upper() == "BSE" else "NSE_EQ"
        return f"{prefix}|{isin.strip()}"
    return None


def _load_top_nse_snapshot() -> List[UniverseInstrument]:
    """Load verified Top-1300 NSE active EQ equity snapshot (including index tiers & IPOs like GROWW)."""
    seeded_equities = [
        UniverseInstrument(
            **{
                **item.__dict__,
                "upstox_instrument_key": _default_upstox_key(
                    item.exchange, item.instrument_type, item.isin, item.upstox_instrument_key
                ),
            }
        )
        for item in INDIAN_EQUITIES
    ]
    curated_by_key: Dict[str, UniverseInstrument] = {
        f"{item.exchange}:{item.symbol.upper()}": item for item in seeded_equities
    }
    snap_path = Path(__file__).resolve().parent / "data" / "nse_top1300.json"
    merged: List[UniverseInstrument] = list(seeded_equities)
    seen_keys = set(curated_by_key.keys())

    if not snap_path.exists():
        return merged

    try:
        records = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return merged

    idx_by_key = {f"{item.exchange}:{item.symbol.upper()}": i for i, item in enumerate(merged)}
    for rec in records:
        sym = str(rec.get("symbol") or "").strip().upper()
        exch = str(rec.get("exchange") or "NSE").strip().upper()
        if not sym:
            continue
        key = f"{exch}:{sym}"
        snap_memberships = tuple(rec.get("index_memberships") or ())
        if key in seen_keys:
            # Enrich curated seed row's index memberships while preserving curated sector/tier metadata
            existing = merged[idx_by_key[key]]
            combined_idx = tuple(dict.fromkeys((*existing.index_memberships, *snap_memberships)))
            merged_isin = existing.isin or rec.get("isin")
            merged[idx_by_key[key]] = UniverseInstrument(
                **{
                    **existing.__dict__,
                    "index_memberships": combined_idx,
                    "isin": merged_isin,
                    "upstox_instrument_key": _default_upstox_key(
                        existing.exchange, existing.instrument_type, merged_isin, existing.upstox_instrument_key
                    ),
                }
            )
            continue

        rec_isin = rec.get("isin")
        merged.append(
            UniverseInstrument(
                symbol=sym,
                yahoo_symbol=str(rec.get("yahoo_symbol") or f"{sym}.NS"),
                name=str(rec.get("name") or sym),
                exchange=exch,
                sector=str(rec.get("sector") or "Equities"),
                instrument_type="EQUITY",
                isin=rec_isin,
                series=str(rec.get("series") or "EQ"),
                lot_size=int(rec.get("lot_size") or 1),
                tick_size=float(rec.get("tick_size") or 0.05),
                index_memberships=snap_memberships,
                upstox_instrument_key=_default_upstox_key(exch, "EQUITY", rec_isin),
                market_cap_tier=str(rec.get("market_cap_tier") or "SMALL_CAP"),
            )
        )
        seen_keys.add(key)
    return merged


DEFAULT_INDIAN_UNIVERSE: List[UniverseInstrument] = INDIAN_INDICES + _load_top_nse_snapshot()


class InstrumentMasterRegistry:
    """Dynamic in-memory + provider-token master supporting CSV/JSON broker dumps."""

    def __init__(self, initial: Optional[List[UniverseInstrument]] = None) -> None:
        self._items: Dict[str, UniverseInstrument] = {}
        for inst in initial or DEFAULT_INDIAN_UNIVERSE:
            if not inst.upstox_instrument_key:
                derived = _default_upstox_key(inst.exchange, inst.instrument_type, inst.isin)
                if derived:
                    inst = UniverseInstrument(**{**inst.__dict__, "upstox_instrument_key": derived})
            self._items[f"{inst.exchange}:{inst.symbol.upper()}"] = inst

    def list_all(self, exchange: Optional[str] = None, index_filter: Optional[str] = None) -> List[UniverseInstrument]:
        items = list(self._items.values())
        if exchange:
            ex = exchange.upper()
            items = [i for i in items if i.exchange.upper() == ex]
        if index_filter:
            idx = index_filter.upper()
            items = [i for i in items if idx in i.index_memberships]
        return items

    def get(self, symbol: str, exchange: str = "NSE") -> UniverseInstrument:
        ex = (exchange or "NSE").strip().upper()
        raw = symbol.strip().upper()
        if raw.endswith("_BSE"):
            clean = raw[:-4]
            ex = "BSE"
        elif raw.endswith(".BO"):
            clean = raw[:-3]
            ex = "BSE"
        elif raw.endswith(".NS"):
            clean = raw[:-3]
            ex = "NSE"
        else:
            clean = raw

        key = f"{ex}:{clean}"
        if key in self._items:
            return self._items[key]

        # If caller queried an alternate exchange for an existing equity (e.g. SBIN on BSE),
        # preserve requested exchange and yahoo suffix (.BO / .NS) instead of leaking NSE into BSE.
        opposite_ex = "NSE" if ex == "BSE" else "BSE"
        twin = self._items.get(f"{opposite_ex}:{clean}")
        if twin and twin.instrument_type == "INDEX":
            return twin

        yahoo_sym = clean if clean.startswith("^") else (f"{clean}.BO" if ex == "BSE" else f"{clean}.NS")
        if twin:
            return UniverseInstrument(
                symbol=clean,
                yahoo_symbol=yahoo_sym,
                name=f"{twin.name} ({ex})",
                exchange=ex,
                sector=twin.sector,
                instrument_type=twin.instrument_type,
                isin=twin.isin,
                bse_code=twin.bse_code,
                tick_size=twin.tick_size,
                market_cap_tier=twin.market_cap_tier,
            )
        return UniverseInstrument(
            symbol=clean,
            yahoo_symbol=yahoo_sym,
            name=clean,
            exchange=ex,
            sector="Equities",
            instrument_type="INDEX" if clean.startswith("^") else "EQUITY",
        )

    def load_kite_instruments_csv(self, csv_text: str) -> int:
        """Merge Zerodha Kite instruments CSV dump (instrument_token, tradingsymbol, exchange, tick_size, lot_size)."""
        reader = csv.DictReader(io.StringIO(csv_text))
        updated = 0
        for row in reader:
            ex = (row.get("exchange") or "").upper()
            sym = (row.get("tradingsymbol") or "").upper()
            if ex not in ("NSE", "BSE") or not sym:
                continue
            key = f"{ex}:{sym}"
            existing = self._items.get(key)
            tick = float(row.get("tick_size") or 0.05)
            lot = int(float(row.get("lot_size") or 1))
            token = str(row.get("instrument_token") or "")
            if existing:
                self._items[key] = UniverseInstrument(
                    **{**existing.__dict__, "kite_token": token, "tick_size": tick, "lot_size": lot}
                )
            else:
                yahoo_sym = f"{sym}.BO" if ex == "BSE" else f"{sym}.NS"
                self._items[key] = UniverseInstrument(
                    symbol=sym,
                    yahoo_symbol=yahoo_sym,
                    name=row.get("name") or sym,
                    exchange=ex,
                    sector="Equities",
                    tick_size=tick,
                    lot_size=lot,
                    kite_token=token,
                )
            updated += 1
        return updated

    def search(
        self,
        query: str,
        exchange: Optional[str] = None,
        limit: int = 40,
    ) -> List[UniverseInstrument]:
        """Fast prefix-first substring search over loaded NSE/BSE instruments."""
        q = (query or "").strip().lower()
        items = self.list_all(exchange=exchange)
        if not q:
            return items[:limit]
        exact: List[UniverseInstrument] = []
        prefix: List[UniverseInstrument] = []
        partial: List[UniverseInstrument] = []
        for item in items:
            sym_l = item.symbol.lower()
            name_l = item.name.lower()
            sec_l = (item.sector or "").lower()
            isin_l = (item.isin or "").lower()
            bse_l = (item.bse_code or "").lower()
            if sym_l == q or bse_l == q or isin_l == q:
                exact.append(item)
            elif sym_l.startswith(q) or name_l.startswith(q):
                prefix.append(item)
            elif q in sym_l or q in name_l or q in sec_l or q in isin_l or q in bse_l:
                partial.append(item)
        return (exact + prefix + partial)[:max(1, limit)]

    def load_nse_equity_l_csv(self, csv_text: str, max_new: int = 1300) -> int:
        """Merge official NSE EQUITY_L.csv active EQ securities into the registry."""
        reader = csv.DictReader(io.StringIO(csv_text))
        added_or_updated = 0
        for row in reader:
            norm = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if norm.get("SERIES") != "EQ":
                continue
            sym = norm.get("SYMBOL", "").upper()
            if not sym:
                continue
            key = f"NSE:{sym}"
            existing = self._items.get(key)
            isin = norm.get("ISIN NUMBER") or None
            lot = int(float(norm.get("MARKET LOT") or 1))
            name = norm.get("NAME OF COMPANY") or sym
            if existing:
                self._items[key] = UniverseInstrument(
                    **{**existing.__dict__, "isin": existing.isin or isin, "lot_size": lot}
                )
            else:
                if added_or_updated >= max_new:
                    continue
                self._items[key] = UniverseInstrument(
                    symbol=sym,
                    yahoo_symbol=f"{sym}.NS",
                    name=name,
                    exchange="NSE",
                    sector="Equities",
                    instrument_type="EQUITY",
                    isin=isin,
                    series="EQ",
                    lot_size=lot,
                    tick_size=0.05,
                    market_cap_tier="SMALL_CAP",
                )
            added_or_updated += 1
        return added_or_updated

    def load_angel_scrip_master_json(self, json_text: str) -> int:
        """Merge Angel One SmartAPI OpenAPIScripMaster.json entries."""
        records = json.loads(json_text)
        updated = 0
        for row in records:
            ex_seg = (row.get("exch_seg") or "").upper()
            if ex_seg not in ("NSE", "BSE"):
                continue
            raw_sym = (row.get("symbol") or "").upper()
            sym = raw_sym.replace("-EQ", "")
            if not sym:
                continue
            key = f"{ex_seg}:{sym}"
            token = str(row.get("token") or "")
            tick = float(row.get("tick_size") or 5.0) / 100.0 if float(row.get("tick_size") or 0) >= 1 else float(row.get("tick_size") or 0.05)
            existing = self._items.get(key)
            if existing:
                self._items[key] = UniverseInstrument(
                    **{**existing.__dict__, "angel_token": token, "tick_size": tick}
                )
            else:
                yahoo_sym = f"{sym}.BO" if ex_seg == "BSE" else f"{sym}.NS"
                self._items[key] = UniverseInstrument(
                    symbol=sym,
                    yahoo_symbol=yahoo_sym,
                    name=row.get("name") or sym,
                    exchange=ex_seg,
                    sector="Equities",
                    tick_size=tick,
                    angel_token=token,
                )
            updated += 1
        return updated

    def search(
        self,
        query: str,
        exchange: Optional[str] = None,
        limit: int = 40,
    ) -> List[UniverseInstrument]:
        """Fast prefix-first substring search over loaded NSE/BSE instruments."""
        q = (query or "").strip().lower()
        items = self.list_all(exchange=exchange)
        if not q:
            return items[:limit]
        exact: List[UniverseInstrument] = []
        prefix: List[UniverseInstrument] = []
        partial: List[UniverseInstrument] = []
        for item in items:
            sym_l = item.symbol.lower()
            name_l = item.name.lower()
            sec_l = (item.sector or "").lower()
            isin_l = (item.isin or "").lower()
            bse_l = (item.bse_code or "").lower()
            if sym_l == q or bse_l == q or isin_l == q:
                exact.append(item)
            elif sym_l.startswith(q) or name_l.startswith(q):
                prefix.append(item)
            elif q in sym_l or q in name_l or q in sec_l or q in isin_l or q in bse_l:
                partial.append(item)
        return (exact + prefix + partial)[:max(1, limit)]

    def load_nse_equity_l_csv(self, csv_text: str, max_new: int = 1300) -> int:
        """Merge official NSE EQUITY_L.csv active EQ securities into the registry."""
        reader = csv.DictReader(io.StringIO(csv_text))
        added_or_updated = 0
        for row in reader:
            norm = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if norm.get("SERIES") != "EQ":
                continue
            sym = norm.get("SYMBOL", "").upper()
            if not sym:
                continue
            key = f"NSE:{sym}"
            existing = self._items.get(key)
            isin = norm.get("ISIN NUMBER") or None
            lot = int(float(norm.get("MARKET LOT") or 1))
            name = norm.get("NAME OF COMPANY") or sym
            if existing:
                self._items[key] = UniverseInstrument(
                    **{**existing.__dict__, "isin": existing.isin or isin, "lot_size": lot}
                )
            else:
                if added_or_updated >= max_new:
                    continue
                self._items[key] = UniverseInstrument(
                    symbol=sym,
                    yahoo_symbol=f"{sym}.NS",
                    name=name,
                    exchange="NSE",
                    sector="Equities",
                    instrument_type="EQUITY",
                    isin=isin,
                    series="EQ",
                    lot_size=lot,
                    tick_size=0.05,
                    market_cap_tier="SMALL_CAP",
                )
            added_or_updated += 1
        return added_or_updated
