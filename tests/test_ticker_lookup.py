"""A symbol must load its own instrument or nothing, never a look-alike name."""
from datetime import date

import pandas as pd
import pytest

from src.data.adapters.yfinance_adapter import YFinanceAdapter
from src.data.models import ALL_SYMBOLS


def resolve(symbol):
    return YFinanceAdapter.__new__(YFinanceAdapter)._resolve_symbol(symbol)


@pytest.mark.parametrize("asked, ticker", [
    ("ITC", "ITC.NS"), ("NIFTY", "^NSEI"), ("NIFTYBANK", "^NSEBANK"), ("Nifty Bank", "^NSEBANK"), ("BAJAJ-AUTO", "BAJAJ-AUTO.NS"), ("M&M", "M&M.NS"), ("ITC.NS", "ITC.NS"), ("LT.NS", "LT.NS"), ("LT", "LT.NS"),
    ("HAL", "HAL.NS"), ("IRCTC.NS", "IRCTC.NS"), ("TATA.NS", "TATA.NS"),
    ("500325.BO", "500325.BO"), ("^NSEI", "^NSEI"), ("BTC-USD", "BTC-USD"), ("GC=F", "GC=F"),
])
def test_never_swaps_instruments(asked, ticker):
    assert resolve(asked) == ticker


def test_every_listed_symbol_and_name_still_resolves():
    for key, info in ALL_SYMBOLS.items():
        assert resolve(key) == info.symbol
        assert resolve(info.symbol) == info.symbol
        assert resolve(info.name) == info.symbol


def test_backtest_fallback_never_tries_a_crypto_ticker_for_a_share(monkeypatch):
    import yfinance as yf
    from src.backtesting.backtest_engine import BacktestEngine
    from src.data import manager
    tried = []
    monkeypatch.setattr(yf, "download", lambda t, **kw: tried.append(t) or pd.DataFrame())
    monkeypatch.setattr(manager.DataManager, "get_ohlcv", lambda *a, **kw: pd.DataFrame())
    BacktestEngine.__new__(BacktestEngine)._load_data("ITC", date(2025, 1, 1), date(2025, 6, 1))
    assert tried == ["ITC.NS", "ITC.BO"]


def test_wrongly_cached_files_are_set_aside(tmp_path):
    from scripts.clear_bad_cache import clear
    folder = tmp_path / "equity"
    folder.mkdir()
    for name in ("ITC_1d", "LT_NS_1d", "RELIANCE_1d", "RELIANCE_NS_1d", "IDX_NSEI_1d", "BTC_1d"):
        (folder / f"{name}.parquet").write_bytes(b"x")
    assert sorted(p.name for p in clear(tmp_path)) == ["ITC_1d.parquet", "LT_NS_1d.parquet"]
    assert (folder / "ITC_1d.parquet.bad").exists() and not (folder / "ITC_1d.parquet").exists()
    assert (folder / "RELIANCE_1d.parquet").exists() and clear(tmp_path) == []
