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


def test_top_1300_nse_universe_includes_groww_and_fast_search() -> None:
    registry = InstrumentMasterRegistry()
    nse_equities = [i for i in registry.list_all(exchange="NSE") if i.instrument_type == "EQUITY"]
    assert len(nse_equities) >= 1300

    groww = registry.get("GROWW", "NSE")
    assert groww.symbol == "GROWW"
    assert groww.yahoo_symbol == "GROWW.NS"
    assert "Billionbrains" in groww.name
    assert groww.isin == "INE0HOQ01053"

    matches = registry.search("GROWW", limit=10)
    assert len(matches) >= 1
    assert matches[0].symbol == "GROWW"


def test_fetch_batch_ohlcv_validates_bulk_candles() -> None:
    from unittest.mock import patch
    from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
    from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider

    idx = pd.date_range("2026-09-01", periods=35, freq="B", tz=IST)
    df = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 500_000},
        index=idx,
    )
    yf_prov = YFinanceFallbackProvider()
    router = MarketDataProviderRouter(providers=[yf_prov])
    engine = IndianStockDataEngine(router=router)

    fake_batch = {
        ("RELIANCE", "NSE"): ProviderFetchResult(True, "yfinance_delayed", FreshnessStatus.HISTORICAL_EOD, df=df),
        ("GROWW", "NSE"): ProviderFetchResult(True, "yfinance_delayed", FreshnessStatus.HISTORICAL_EOD, df=df),
    }
    with patch.object(yf_prov, "fetch_batch_candles", return_value=fake_batch):
        reports = engine.fetch_batch_ohlcv([("RELIANCE", "NSE"), ("GROWW", "NSE")], timeframe="1d", min_bars=25)
    assert reports[("RELIANCE", "NSE")].passed is True
    assert reports[("GROWW", "NSE")].passed is True


def test_batch_provider_selection_skips_providers_without_bulk_support() -> None:
    from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
    from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider

    class PerSymbolOnlyProvider(MarketDataProvider):
        def get_capabilities(self) -> ProviderCapabilities:
            return ProviderCapabilities(
                "broker_only", "Broker (no bulk)", ("1d",), (), {"1d": 100}, "", 10.0, 600, 0, False, False, False, FreshnessStatus.DELAYED, ""
            )

        def is_configured(self) -> bool:
            return True

        def fetch_historical_candles(self, symbol, timeframe, start_dt, end_dt, exchange="NSE", instrument_token=None):
            return ProviderFetchResult(False, "broker_only", FreshnessStatus.UNAVAILABLE, error="not batched")

    yf_prov = YFinanceFallbackProvider()
    engine = IndianStockDataEngine(
        router=MarketDataProviderRouter(providers=[PerSymbolOnlyProvider(), yf_prov])
    )

    # A configured broker without fetch_batch_candles must not disable bulk fetch.
    assert engine._active_batch_provider("1d") is yf_prov


def test_bhavcopy_sqlite_store_roundtrip_and_quotes(tmp_path) -> None:
    from app.engines.data_ingestion.bhavcopy_sync import NSEBhavcopyStore

    store = NSEBhavcopyStore(db_path=tmp_path / "test_bhav.sqlite")
    with store._connect() as conn:
        conn.executemany(
            "INSERT INTO synced_dates (trade_date, row_count, synced_at) VALUES (?, ?, ?)",
            [("2026-12-04", 2, "2026-12-04T16:00:00Z"), ("2026-12-07", 2, "2026-12-07T16:00:00Z")],
        )
        conn.executemany(
            "INSERT INTO eod_bars (symbol, trade_date, open, high, low, close, volume, traded_value) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("GROWW", "2026-12-04", 230.0, 242.0, 229.0, 241.0, 10_000_000, 2.4e9),
                ("GROWW", "2026-12-07", 242.0, 243.0, 235.0, 236.34, 23_896_642, 5.6e9),
            ],
        )
        conn.commit()

    dfs = store.get_batch_dfs(["GROWW"])
    assert "GROWW" in dfs and len(dfs["GROWW"]) == 2
    assert float(dfs["GROWW"]["close"].iloc[-1]) == 236.34

    quotes = store.get_latest_quotes()
    assert quotes["GROWW"]["last_price"] == 236.34
    assert quotes["GROWW"]["change_pct"] == round(((236.34 / 241.0) - 1.0) * 100.0, 2)


def test_yfinance_batch_does_not_cache_failures() -> None:
    from datetime import datetime
    from unittest.mock import patch
    from app.engines.data_ingestion.providers.yfinance_fallback import YFinanceFallbackProvider
    from app.engines.data_ingestion.universe import UniverseInstrument

    yf_prov = YFinanceFallbackProvider()
    inst = UniverseInstrument(
        symbol="RELIANCE", yahoo_symbol="RELIANCE.NS", name="Reliance Industries", exchange="NSE", sector="Energy"
    )
    end_dt = datetime(2026, 12, 16, 15, 30, tzinfo=IST)
    start_dt = datetime(2026, 6, 16, 9, 15, tzinfo=IST)

    with patch("app.engines.data_ingestion.providers.yfinance_fallback.yf.download", return_value=pd.DataFrame()):
        res1 = yf_prov.fetch_batch_candles([inst], "1d", start_dt, end_dt)
    assert res1[("RELIANCE", "NSE")].success is False
    assert len(yf_prov._candle_cache) == 0


def test_universe_and_router_populate_upstox_instrument_keys() -> None:
    from app.engines.data_ingestion.universe import UniverseInstrument

    registry = InstrumentMasterRegistry()
    assert registry.get("NIFTY50", "NSE").upstox_instrument_key == "NSE_INDEX|Nifty 50"
    assert registry.get("SENSEX", "BSE").upstox_instrument_key == "BSE_INDEX|SENSEX"
    assert registry.get("RELIANCE", "NSE").upstox_instrument_key == "NSE_EQ|INE002A01018"
    assert registry.get("RELIANCE", "BSE").upstox_instrument_key == "BSE_EQ|INE002A01018"

    # Dynamically constructed equity without explicit upstox_instrument_key derives from ISIN
    dyn = UniverseInstrument(
        symbol="TCS", yahoo_symbol="TCS.NS", name="TCS", exchange="NSE", sector="IT", isin="INE467B01029"
    )
    assert MarketDataProviderRouter._token_for_provider("upstox_v3", dyn) == "NSE_EQ|INE467B01029"


def test_upstox_provider_merges_historical_and_intraday_candles() -> None:
    from unittest.mock import MagicMock, patch

    provider = UpstoxProvider()
    provider.access_token = "test-token"
    today_ist = datetime.now(IST).date()
    yesterday_ist = (datetime.now(IST) - pd.Timedelta(days=1)).date()

    hist_resp = MagicMock()
    hist_resp.status_code = 200
    hist_resp.json.return_value = {
        "status": "success",
        "data": {
            "candles": [
                [f"{yesterday_ist.isoformat()}T15:25:00+05:30", 100.0, 101.0, 99.5, 100.5, 1000, 0]
            ]
        },
    }
    intraday_resp = MagicMock()
    intraday_resp.status_code = 200
    intraday_resp.json.return_value = {
        "status": "success",
        "data": {
            "candles": [
                [f"{today_ist.isoformat()}T09:15:00+05:30", 101.0, 102.0, 100.5, 101.5, 2000, 0]
            ]
        },
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.get.side_effect = [hist_resp, intraday_resp]

    with patch.object(provider, "_client", mock_client):
        res = provider.fetch_historical_candles(
            symbol="RELIANCE",
            timeframe="5m",
            start_dt=datetime.now(IST) - pd.Timedelta(days=2),
            end_dt=datetime.now(IST),
            instrument_token="NSE_EQ|INE002A01018",
        )

    assert res.success is True
    assert len(res.df) == 2
    assert float(res.df["close"].iloc[-1]) == 101.5
