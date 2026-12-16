import numpy as np
import pandas as pd

from app.engines.market_intelligence.breadth import (
    compute_historical_breadth_series,
    compute_universe_breadth,
)
from app.engines.market_intelligence.sector_rankings import compute_sector_group_rankings
from app.engines.screener.minervini import evaluate_minervini_trend_template
from app.schemas.signal import HorizonType
from app.services.signal_service import SCANNER_PRESETS, resolve_scanner_preset


def test_stockbee_universe_breadth_and_historical_series() -> None:
    idx = pd.date_range("2025-01-01", periods=60, freq="D")
    up = pd.DataFrame({"close": np.linspace(100.0, 140.0, 60)}, index=idx)
    up.iloc[-1, 0] = up.iloc[-2, 0] * 1.05  # +5% on last bar
    down = pd.DataFrame({"close": np.linspace(140.0, 90.0, 60)}, index=idx)
    down.iloc[-1, 0] = down.iloc[-2, 0] * 0.95  # -5% on last bar

    res = compute_universe_breadth({"AAA": up, "BBB": down})
    assert res["universe_count"] == 2
    assert res["pct_above_sma50"] == 50.0
    assert res["up_4pct_count"] == 1
    assert res["down_4pct_count"] == 1

    hist = compute_historical_breadth_series({"AAA": up, "BBB": down})
    assert len(hist) == 60
    assert float(hist["pct_above_sma50"].iloc[-1]) == 50.0


def test_minervini_trend_template_passes_uptrend_and_fails_downtrend() -> None:
    idx = pd.date_range("2024-01-01", periods=260, freq="D")
    uptrend = pd.DataFrame({"close": np.linspace(100.0, 220.0, 260)}, index=idx)
    downtrend = pd.DataFrame({"close": np.linspace(220.0, 100.0, 260)}, index=idx)

    ok = evaluate_minervini_trend_template(uptrend, rs_rank=80.0)
    bad = evaluate_minervini_trend_template(downtrend, rs_rank=80.0)

    assert ok["passed"] is True
    assert bad["passed"] is False


def test_minervini_and_canslim_presets_registered() -> None:
    assert "MINERVINI_TREND" in SCANNER_PRESETS
    assert "CANSLIM_RS" in SCANNER_PRESETS
    resolved = resolve_scanner_preset(
        "MINERVINI_TREND",
        horizon=HorizonType.SHORT_TERM,
        action_filter=None,
        regime_filter=None,
        min_expected_return=None,
        min_rr=None,
        min_reliability=None,
        min_rel_volume=None,
    )
    assert resolved["horizon"] == HorizonType.SWING
    assert resolved["minervini_only"] is True
    assert resolved["consolidation_only"] is False

    cb_resolved = resolve_scanner_preset(
        "CONSOLIDATION_BREAKOUT",
        horizon=HorizonType.SWING,
        action_filter=None,
        regime_filter=None,
        min_expected_return=None,
        min_rr=None,
        min_reliability=None,
        min_rel_volume=None,
    )
    assert cb_resolved["consolidation_only"] is True


def test_sector_group_rankings_orders_strongest_sector_first() -> None:
    idx = pd.date_range("2025-01-01", periods=70, freq="D")
    bench = pd.DataFrame({"close": np.linspace(100.0, 105.0, 70)}, index=idx)
    it_df = pd.DataFrame({"close": np.linspace(100.0, 130.0, 70)}, index=idx)
    auto_df = pd.DataFrame({"close": np.linspace(100.0, 95.0, 70)}, index=idx)

    rankings = compute_sector_group_rankings(
        {"TCS": it_df, "MARUTI": auto_df},
        {"TCS": "IT", "MARUTI": "Auto"},
        benchmark_df=bench,
    )
    assert [r["sector"] for r in rankings] == ["IT", "Auto"]
    assert rankings[0]["rank"] == 1
    assert rankings[0]["rs_vs_benchmark_20d_pct"] > 0
