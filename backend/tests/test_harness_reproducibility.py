from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from edge_discovery import (  # noqa: E402
    compute_causal_base_rates,
    compute_ohlcv_snapshot_hash,
    verify_cache_snapshot_hash,
)


def test_causal_base_rate_has_no_bar_i_lookahead() -> None:
    y1 = np.array([1, 0, 1, 0, 1], dtype=int)
    y2 = np.array([1, 0, 0, 1, 0], dtype=int)

    r1 = compute_causal_base_rates(y1)
    r2 = compute_causal_base_rates(y2)

    # Bar 0 uses neutral prior 0.5; bar 1 uses only bar 0; bar 2 uses bars 0..1 (identical for y1 and y2)
    assert r1[0] == 0.5
    assert r1[1] == 1.0
    assert r1[2] == 0.5
    assert np.allclose(r1[:3], r2[:3])


def test_verify_cache_snapshot_hash_passes_and_fails_on_mismatch() -> None:
    idx = pd.date_range("2025-01-01", periods=3, freq="D")
    ds1 = {"RELIANCE": pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx)}
    ds2 = {"RELIANCE": pd.DataFrame({"close": [100.0, 101.0, 105.0]}, index=idx)}

    h1 = compute_ohlcv_snapshot_hash(ds1)
    verify_cache_snapshot_hash({"ohlcv_snapshot_hash": h1}, ds1)

    with pytest.raises(ValueError, match="snapshot hash mismatch"):
        verify_cache_snapshot_hash({"ohlcv_snapshot_hash": h1}, ds2)


def test_committed_metrics_have_no_windows_drive_paths() -> None:
    docs = Path(__file__).resolve().parents[2] / "docs"
    if not docs.exists():
        pytest.skip("docs/ directory not present in container image")
    for name in ("phase2_metrics.json", "edge_discovery_metrics.json", "research_lab_results.json"):
        text = (docs / name).read_text(encoding="utf-8")
        assert "C:\\\\" not in text and "D:\\\\" not in text
