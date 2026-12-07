"""India-Specific Market Intelligence Dataset Catalog & Provenance Registry."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class IndiaDatasetDescriptor:
    """Metadata describing an Indian market intelligence dataset's source, cadence & availability."""

    dataset_key: str
    title: str
    source: str
    update_frequency: str
    availability_status: str  # AVAILABLE_LIVE | AVAILABLE_DELAYED | AVAILABLE_EOD | REQUIRES_AUTHORIZED_FEED
    notes: str


INDIA_INTELLIGENCE_CATALOG: List[IndiaDatasetDescriptor] = [
    IndiaDatasetDescriptor(
        "nifty_direction",
        "NIFTY 50 Direction & Regime",
        "Exchange Index Feed / YFinance Fallback",
        "1m–1d",
        "AVAILABLE_DELAYED",
        "Computed live from NIFTY 50 EMA/ADX structure; upgrades to LIVE with Kite/Upstox/Dhan.",
    ),
    IndiaDatasetDescriptor(
        "sector_performance",
        "Sectoral Indices (Bank, IT, Auto, Pharma, FinServ)",
        "NSE Sectoral Indices",
        "Intraday / EOD",
        "AVAILABLE_DELAYED",
        "Tracks BANKNIFTY, NIFTYIT, NIFTYAUTO, NIFTYPHARMA, NIFTYFINSERVICE.",
    ),
    IndiaDatasetDescriptor(
        "advance_decline_ratio",
        "Advance / Decline Ratio & Market Breadth",
        "Tracked NSE Equity Universe",
        "Intraday / EOD",
        "AVAILABLE_DELAYED",
        "Computed from validated advancing vs declining equities in the active universe.",
    ),
    IndiaDatasetDescriptor(
        "india_vix",
        "India VIX Volatility Index",
        "NSE Volatility Index (^INDIAVIX)",
        "Intraday / EOD",
        "AVAILABLE_DELAYED",
        "Measures implied 30-day NIFTY volatility; flags elevated risk-off regimes.",
    ),
    IndiaDatasetDescriptor(
        "delivery_percentage",
        "Security-wise Delivery Qty & Delivery %",
        "NSE MTO / UDiFF Bhavcopy Archive",
        "Daily EOD (~18:00 IST)",
        "AVAILABLE_EOD",
        "Parsed from staged NSE MTO / UDiFF files when UDIFF_BHAVCOPY_DIR is configured.",
    ),
    IndiaDatasetDescriptor(
        "fii_dii_activity",
        "FII / DII Cash & Derivatives Net Flows",
        "NSE / NSDL / Authorized Institutional Feed",
        "Daily EOD (~19:30 IST)",
        "REQUIRES_AUTHORIZED_FEED",
        "Ingested into india_market_intel_records via authorized EOD report pipeline; never fabricated.",
    ),
    IndiaDatasetDescriptor(
        "bulk_block_deals",
        "NSE / BSE Bulk & Block Deals",
        "Exchange Daily Disclosures",
        "Daily EOD",
        "REQUIRES_AUTHORIZED_FEED",
        "Requires exchange disclosure CSV/authorized vendor; persisted in india_market_intel_records.",
    ),
    IndiaDatasetDescriptor(
        "earnings_calendar",
        "Corporate Results & Earnings Calendar",
        "NSE / BSE Corporate Filings",
        "Daily",
        "REQUIRES_AUTHORIZED_FEED",
        "Ingested from official exchange announcement feeds when connected.",
    ),
    IndiaDatasetDescriptor(
        "corporate_announcements",
        "Corporate Announcements & Board Outcomes",
        "NSE / BSE Listing Center Feed",
        "Event-driven",
        "REQUIRES_AUTHORIZED_FEED",
        "Stored in india_market_intel_records when authorized exchange feed is active.",
    ),
    IndiaDatasetDescriptor(
        "promoter_pledge_changes",
        "Promoter Share Pledge & Encumbrance Changes",
        "SEBI SAST / Exchange Disclosures",
        "Quarterly / Event",
        "REQUIRES_AUTHORIZED_FEED",
        "Requires authorized fundamental/filing vendor feed.",
    ),
    IndiaDatasetDescriptor(
        "asm_gsm_restrictions",
        "ASM / GSM Surveillance Restrictions",
        "NSE / BSE Surveillance Circulars (REG_IND)",
        "Daily Pre-Open",
        "REQUIRES_AUTHORIZED_FEED",
        "Stored per-instrument in instruments.surveillance_tier when exchange surveillance file is loaded.",
    ),
    IndiaDatasetDescriptor(
        "circuit_limits",
        "Upper & Lower Circuit Price Bands",
        "Exchange Price Band Master",
        "Daily Pre-Open",
        "REQUIRES_AUTHORIZED_FEED",
        "Stored per-instrument in instruments.circuit_limit_pct when master file is loaded.",
    ),
    IndiaDatasetDescriptor(
        "fno_ban_list",
        "F&O Ban List (>95% MWPL)",
        "NSE Clearing MWPL Daily Report",
        "Daily Post-Close",
        "REQUIRES_AUTHORIZED_FEED",
        "Updates instruments.fno_ban_active when daily NSE F&O ban report is ingested.",
    ),
    IndiaDatasetDescriptor(
        "futures_basis_rollover",
        "Index & Stock Futures Basis / Rollover %",
        "UDiFF F&O Bhavcopy / Broker API (OI)",
        "Intraday / EOD",
        "REQUIRES_AUTHORIZED_FEED",
        "Computable when Kite/Upstox/Dhan OI or F&O UDiFF Bhavcopy is connected.",
    ),
    IndiaDatasetDescriptor(
        "options_oi_pcr",
        "Options Open Interest & Put-Call Ratio (PCR)",
        "Upstox Option Greeks / Kite / Dhan OI API",
        "1m–5m / EOD",
        "REQUIRES_AUTHORIZED_FEED",
        "Populated when licensed broker derivatives feed is configured.",
    ),
]


def build_india_datasets_status(
    has_live_broker: bool,
    has_udiff_dir: bool,
    ingested_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Return honest provenance & availability status for all India-specific datasets."""
    overrides = ingested_overrides or {}
    rows: List[Dict[str, Any]] = []

    for desc in INDIA_INTELLIGENCE_CATALOG:
        avail = desc.availability_status
        if has_live_broker and desc.dataset_key in (
            "nifty_direction",
            "sector_performance",
            "advance_decline_ratio",
            "india_vix",
            "futures_basis_rollover",
            "options_oi_pcr",
        ):
            avail = "AVAILABLE_LIVE"
        elif has_udiff_dir and desc.dataset_key == "delivery_percentage":
            avail = "AVAILABLE_EOD"

        override = overrides.get(desc.dataset_key, {})
        rows.append(
            {
                "dataset_key": desc.dataset_key,
                "title": desc.title,
                "source": override.get("source", desc.source),
                "update_frequency": desc.update_frequency,
                "availability_status": override.get("availability_status", avail),
                "last_updated": override.get("last_updated"),
                "summary": override.get("summary"),
                "notes": desc.notes,
            }
        )
    return rows
