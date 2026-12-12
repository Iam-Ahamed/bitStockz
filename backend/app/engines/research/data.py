"""Deterministic research dataset loading.

Research experiments must be reproducible.  The default source is the local NSE UDiFF
bhavcopy SQLite archive (offline, immutable once synced).  A caller may inject its own
``symbol -> DataFrame`` mapping so tests and reproductions are fully deterministic.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore, get_shared_bhavcopy_store


@dataclass
class ResearchDataset:
    """A reproducible, point-in-time price panel for one experiment."""

    symbols: List[str]
    frames: Dict[str, pd.DataFrame]
    source: str
    start_date: Optional[str]
    end_date: Optional[str]
    requested_symbols: List[str] = field(default_factory=list)
    dropped_symbols: Dict[str, str] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """SHA-256 over the actual bars so a dataset can be verified later."""
        digest = hashlib.sha256()
        for sym in sorted(self.frames):
            df = self.frames[sym]
            digest.update(sym.encode("utf-8"))
            digest.update(str(len(df)).encode("utf-8"))
            for col in ("open", "high", "low", "close", "volume"):
                if col in df.columns:
                    digest.update(df[col].to_numpy(dtype="float64").tobytes())
        return digest.hexdigest()

    def to_metadata(self) -> Dict[str, object]:
        return {
            "symbols": list(self.symbols),
            "requested_symbols": list(self.requested_symbols),
            "source": self.source,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "bars_per_symbol": {s: int(len(df)) for s, df in self.frames.items()},
            "dropped_symbols": dict(self.dropped_symbols),
            "fingerprint_sha256": self.fingerprint,
        }


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    if len(cols) < 5:
        return pd.DataFrame()
    out = df[cols].copy()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[(out["open"] > 0) & (out["close"] > 0)]
    return out


def load_research_datasets(
    symbols: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_bars: int = 750,
    min_bars: int = 120,
    store: Optional[NSEBhavcopyStore] = None,
) -> ResearchDataset:
    """Load and validate an offline price panel from the local bhavcopy archive."""
    clean = list(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))
    bhav = store or get_shared_bhavcopy_store()
    raw = bhav.get_batch_dfs(clean, start_date=start_date, end_date=end_date)

    frames: Dict[str, pd.DataFrame] = {}
    dropped: Dict[str, str] = {}
    for sym in clean:
        df = raw.get(sym)
        if df is None or df.empty:
            dropped[sym] = "no_bars_in_archive"
            continue
        norm = _normalize_frame(df)
        if len(norm) > max_bars:
            norm = norm.tail(max_bars)
        if len(norm) < min_bars:
            dropped[sym] = f"insufficient_bars:{len(norm)}<{min_bars}"
            continue
        frames[sym] = norm

    actual_start = None
    actual_end = None
    if frames:
        all_idx = [df.index.min() for df in frames.values()] + [df.index.max() for df in frames.values()]
        actual_start = str(min(all_idx))[:10]
        actual_end = str(max(all_idx))[:10]

    return ResearchDataset(
        symbols=list(frames.keys()),
        frames=frames,
        source="nse_bhavcopy_sqlite",
        start_date=actual_start,
        end_date=actual_end,
        requested_symbols=clean,
        dropped_symbols=dropped,
    )


def dataset_from_frames(frames: Dict[str, pd.DataFrame], source: str = "injected") -> ResearchDataset:
    """Build a validated dataset from injected frames (tests / reproductions)."""
    clean_frames: Dict[str, pd.DataFrame] = {}
    dropped: Dict[str, str] = {}
    for sym, df in frames.items():
        norm = _normalize_frame(df)
        if norm.empty:
            dropped[sym] = "empty_or_malformed"
            continue
        clean_frames[sym.upper()] = norm
    actual_start = None
    actual_end = None
    if clean_frames:
        mins = [df.index.min() for df in clean_frames.values()]
        maxs = [df.index.max() for df in clean_frames.values()]
        actual_start = str(min(mins))[:10]
        actual_end = str(max(maxs))[:10]
    return ResearchDataset(
        symbols=list(clean_frames.keys()),
        frames=clean_frames,
        source=source,
        start_date=actual_start,
        end_date=actual_end,
        requested_symbols=list(frames.keys()),
        dropped_symbols=dropped,
    )
