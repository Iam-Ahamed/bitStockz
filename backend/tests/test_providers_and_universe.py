"""Tests for Indian Stock Universe Master, Provider Capabilities, UDiFF Bhavcopy & Failover."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from app.engines.data_ingestion.providers.base import (
    FreshnessStatus,
    MarketDataProvider,
    ProviderCapabilities,
    ProviderFetchResult,
)
from app.engines.data_ingestion.providers.bhavcopy_udiff import UDiFFBhavcopyProvider
from app.engines.data_ingestion.providers.dhan import DhanProvider
from app.engines.data_ingestion.providers.kite_connect import KiteConnectProvider
from app.engines.data_ingestion.providers.router import MarketDataProviderRouter
from app.engines.data_ingestion.providers.upstox import UpstoxProvider
from app.engines.data_ingestion.universe import InstrumentMasterRegistry

IST = ZoneInfo("Asia/Kolkata")


def test_universe_covers_nse_bse_and_required_indices() -> None:
    registry = InstrumentMasterRegistry()
    symbols = {i.symbol for i in registry.list_all()}
    for required in (
        "NIFTY50",
        "NIFTYNEXT50",
        "NIFTY100",
        "NIFTY200",
        "NIFTY500",
        "NIFTYMIDCAP150",
        "NIFTYSMALLCAP250",
        "BANKNIFTY",
        "NIFTYIT",
        "NIFTYAUTO",
        "NIFTYPHARMA",
        "NIFTYFINSERVICE",
        "INDIAVIX",
        "SENSEX",
    ):
        assert required in symbols

    assert len(registry.list_all(exchange="BSE")) >= 3
    assert len(registry.list_all(exchange="NSE")) >= 20


def test_instrument_master_parses_kite_csv_and_angel_json() -> None:
    registry = InstrumentMasterRegistry()
    kite_csv = (
        "instrument_token,tradingsymbol,name,exchange,tick_size,lot_size\n"
        "738561,RELIANCE,RELIANCE INDUSTRIES,NSE,0.05,1\n"
    )
    assert registry.load_kite_instruments_csv(kite_csv) == 1
    assert registry.get("RELIANCE", "NSE").kite_token == "738561"

    angel_json = '[{"token":"2885","symbol":"RELIANCE-EQ","name":"RELIANCE","exch_seg":"NSE","tick_size":"5"}]'
    assert registry.load_angel_scrip_master_json(angel_json) == 1
    assert registry.get("RELIANCE", "NSE").angel_token == "2885"


def test_provider_capabilities_respect_actual_api_docs() -> None:
    kite_cap = KiteConnectProvider().get_capabilities()
    assert "1wk" not in kite_cap.supported_timeframes
    assert "1wk" in kite_cap.resampled_timeframes
    assert kite_cap.max_days_per_request["1m"] == 60

    dhan_cap = DhanProvider().get_capabilities()
    assert "3m" not in dhan_cap.supported_timeframes
    assert "30m" not in dhan_cap.supported_timeframes
    assert "3m" in dhan_cap.resampled_timeframes
    assert dhan_cap.max_days_per_request["5m"] == 90

    upstox_cap = UpstoxProvider().get_capabilities()
    assert "1wk" in upstox_cap.supported_timeframes
    assert upstox_cap.market_depth_levels == 30


def test_udiff_bhavcopy_and_mto_delivery_parsing() -> None:
    csv_bytes = (
        b"TckrSymb,ISIN,SctySrs,TradDt,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd\n"
        b"RELIANCE,INE002A01018,EQ,2026-12-03,1330.0,1348.0,1325.0,1341.6,8500000,11390000000.0,210000\n"
    )
    df = UDiFFBhavcopyProvider.parse_udiff_csv_bytes(csv_bytes)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "RELIANCE"
    assert float(df.iloc[0]["close"]) == 1341.6

    mto_text = "10,HEADER\n20,RELIANCE,EQ,8500000,4675000,55.00\n"
    deliv = UDiFFBhavcopyProvider.parse_delivery_mto_text(mto_text)
    assert deliv["RELIANCE"]["delivery_pct"] == 55.0


def test_provider_router_records_failure_and_fails_over() -> None:
    class FailingBroker(MarketDataProvider):
        def get_capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                "mock_fail", "Mock Fail Broker", ("1d",), (), {"1d": 100}, "", 3.0, 180, 5, False, False, True, FreshnessStatus.LIVE, ""
            )

        def is_configured(self) -> bool:
            return True

        def fetch_historical_candles(self, symbol, timeframe, start_dt, end_dt, exchange="NSE", instrument_token=None):
            return ProviderFetchResult(False, "mock_fail", FreshnessStatus.UNAVAILABLE, error="HTTP 429 rate limited")

    class HealthyFallback(MarketDataProvider):
        def get_capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                "mock_ok", "Mock OK Provider", ("1d",), (), {"1d": 100}, "", 10.0, 600, 0, False, False, False, FreshnessStatus.DELAYED, ""
            )

        def is_configured(self) -> bool:
            return True

        def fetch_historical_candles(self, symbol, timeframe, start_dt, end_dt, exchange="NSE", instrument_token=None):
            idx = pd.date_range("2026-12-01", periods=5, freq="B", tz="UTC")
            df = pd.DataFrame({"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000}, index=idx)
            return ProviderFetchResult(True, "mock_ok", FreshnessStatus.DELAYED, df=df)

    router = MarketDataProviderRouter(providers=[FailingBroker(), HealthyFallback()])
    inst = InstrumentMasterRegistry().get("RELIANCE", "NSE")
    res = router.fetch_candles(inst, "1d", datetime(2026, 12, 1, tzinfo=IST), datetime(2026, 12, 4, tzinfo=IST))
    assert res.success is True
    assert res.provider_name == "mock_ok"
    assert any("Mock Fail Broker failed" in w for w in res.warnings)
