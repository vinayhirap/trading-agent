"""Live ticks over the NSE snapshot: no network."""
import time
from datetime import datetime

from src.analysis import options_live as live
from src.analysis.options_oi import OptionsOIAnalyzer
from src.streaming.angel_one_ticker import AngelOneTicker

NOW = datetime(2027, 1, 1, 9, 35)


def _chain():
    leg = {"openInterest": 1000, "changeinOpenInterest": 100, "totalTradedVolume": 5000, "lastPrice": 90}
    data = [{"expiryDates": "05-Jan-2027", "CE": {"strikePrice": k, **leg}, "PE": {"strikePrice": k, **leg}}
            for k in range(24000, 26001, 50)]
    raw = {"records": {"underlyingValue": 25000, "data": data, "timestamp": "01-Jan-2027 09:30:00"},
           "expiry": "05-Jan-2027"}
    return OptionsOIAnalyzer()._parse_chain(raw, "NIFTY", 10)


def _tick(oi, ltp=120.0, at=None):
    return {"ltp": ltp, "close": 100.0, "oi": oi, "volume": 5000 * 65, "at": at or time.time()}


def test_units_are_measured_and_totals_follow_the_ticks():
    chain = _chain()
    out, info = live.overlay(chain, {"1": (25000.0, "call")}, {"1": _tick(1200 * 65)}, 25060.0, NOW)
    row = next(s for s in out._full if s.strike == 25000)
    assert (row.call_oi, row.call_oi_chg, row.call_ltp, row.call_chg) == (1200, 300, 120.0, 20.0)
    assert out.total_call_oi == chain.total_call_oi + 200 and out.atm_strike == 25050 and info["on"]
    assert chain.spot_price == 25000 and chain._full[20].call_oi == 1000      # snapshot untouched


def test_unknown_units_leave_oi_alone_and_old_ticks_are_not_live():
    out, info = live.overlay(_chain(), {"1": (25000.0, "call")},
                             {"1": _tick(9_000_000, at=time.time() - 60)}, 25060.0, NOW)
    assert info == {"on": False, "contracts": 1, "oi": False, "nse_time": "01-Jan-2027 09:30:00"}
    assert out.spot_price == 25000 and next(s for s in out._full if s.strike == 25000).call_oi == 1000


def test_contract_list_and_option_ticks():
    rows = [{"exch_seg": "NFO", "instrumenttype": "OPTIDX", "name": "NIFTY", "expiry": "05JAN2027",
             "strike": "2500000.000000", "symbol": "NIFTY05JAN2725000PE", "token": "7"}]
    assert list(live.index_contracts(rows).values()) == [{(25000.0, "put"): "7"}]
    t = AngelOneTicker()
    t._on_tick(None, {"exchange_type": 2, "token": "7", "last_traded_price": 10175,
                      "closed_price": 9000, "open_interest": 650, "volume_trade_for_the_day": 130})
    assert t.option_ticks["7"]["ltp"] == 101.75 and t.option_version == 1


def test_stream_sends_the_page_data_and_resends_on_a_tick(monkeypatch):
    import asyncio

    from src.streaming.angel_one_ticker import angel_one_ticker as t

    chain, sent = _chain(), []
    monkeypatch.setattr(OptionsOIAnalyzer, "get_chain", lambda self, s, expiry_index=0: chain)
    monkeypatch.setattr(live, "contracts", lambda s, e: {"9": (25000.0, "call")})
    monkeypatch.setattr(t, "option_ticks", {})
    monkeypatch.setattr(t, "option_version", 0)
    from src.utils.market_hours import MarketHours
    monkeypatch.setattr(MarketHours, "is_nse_tradeable", lambda self: True)
    monkeypatch.setattr(MarketHours, "now_ist", lambda self: NOW)

    class Socket:
        async def accept(self):
            pass

        async def send_json(self, data):
            sent.append(data)
            if len(sent) == 2:
                raise RuntimeError("closed")
            t.option_ticks["9"] = _tick(1000 * 65, ltp=111.0)
            t.option_version += 1

    asyncio.run(asyncio.wait_for(live.stream(Socket(), "NIFTY50", 0, 10000), 5))
    assert [next(s for s in d["chain"]["strikes"] if s["strike"] == 25000)["call_ltp"] for d in sent] == [90, 111.0]


def test_a_tick_older_than_the_snapshot_is_ignored():
    out, info = live.overlay(_chain(), {"1": (25000.0, "call")},
                             {"1": _tick(1200 * 65, ltp=5.0, at=time.time() - 3600)}, None, NOW)
    assert next(s for s in out._full if s.strike == 25000).call_ltp == 90 and info["contracts"] == 0
