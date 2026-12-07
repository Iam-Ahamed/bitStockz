"""Dynamic Indian Stock Universe Master covering NSE, BSE, Broad & Sectoral Indices."""

import csv
import io
import json
from dataclasses import dataclass, field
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


# Broad, Midcap, Smallcap, Volatility & Sectoral Indian Indices
INDIAN_INDICES: List[UniverseInstrument] = [
    UniverseInstrument("NIFTY50", "^NSEI", "NIFTY 50", "NSE", "Broad Index", "INDEX", index_memberships=("BENCHMARK",)),
    UniverseInstrument("NIFTYNEXT50", "^NSMIDCP", "NIFTY Next 50", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",)),
    UniverseInstrument("NIFTY100", "^CNX100", "NIFTY 100", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",)),
    UniverseInstrument("NIFTY200", "^CNX200", "NIFTY 200", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",)),
    UniverseInstrument("NIFTY500", "^CRSLDX", "NIFTY 500", "NSE", "Broad Index", "INDEX", index_memberships=("BROAD",)),
    UniverseInstrument("NIFTYMIDCAP150", "NIFTYMIDCAP150.NS", "NIFTY Midcap 150", "NSE", "Midcap Index", "INDEX", index_memberships=("MIDCAP",)),
    UniverseInstrument("NIFTYSMALLCAP250", "NIFTYSMLCAP250.NS", "NIFTY Smallcap 250", "NSE", "Smallcap Index", "INDEX", index_memberships=("SMALLCAP",)),
    UniverseInstrument("BANKNIFTY", "^NSEBANK", "NIFTY Bank", "NSE", "Banking Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYIT", "^CNXIT", "NIFTY IT", "NSE", "IT Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYAUTO", "^CNXAUTO", "NIFTY Auto", "NSE", "Auto Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYPHARMA", "^CNXPHARMA", "NIFTY Pharma", "NSE", "Pharma Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYFINSERVICE", "^CNXFIN", "NIFTY Financial Services", "NSE", "Financials Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYFMCG", "^CNXFMCG", "NIFTY FMCG", "NSE", "FMCG Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("NIFTYMETAL", "^CNXMETAL", "NIFTY Metal", "NSE", "Metals Index", "INDEX", index_memberships=("SECTORAL",)),
    UniverseInstrument("INDIAVIX", "^INDIAVIX", "India VIX Volatility Index", "NSE", "Volatility", "INDEX", index_memberships=("VOLATILITY",)),
    UniverseInstrument("SENSEX", "^BSESN", "BSE SENSEX", "BSE", "Broad Index", "INDEX", index_memberships=("BENCHMARK",)),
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
    UniverseInstrument("TATAMOTORS", "TATAMOTORS.NS", "Tata Motors Ltd", "NSE", "Auto", isin="INE155A01022", bse_code="500570", index_memberships=("NIFTY50", "NIFTYAUTO", "NIFTY500")),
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

DEFAULT_INDIAN_UNIVERSE: List[UniverseInstrument] = INDIAN_INDICES + INDIAN_EQUITIES


class InstrumentMasterRegistry:
    """Dynamic in-memory + provider-token master supporting CSV/JSON broker dumps."""

    def __init__(self, initial: Optional[List[UniverseInstrument]] = None) -> None:
        self._items: Dict[str, UniverseInstrument] = {}
        for inst in initial or DEFAULT_INDIAN_UNIVERSE:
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
