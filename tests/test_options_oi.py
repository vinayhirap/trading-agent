"""NSE option chain fetch and logger. NSE is faked: no network."""
import csv
import json
import os
import time
from datetime import date, datetime, timedelta

import pytest

from scripts import oi_log
from src.analysis import options_oi as oi


def _day(n):
    return (date.today() + timedelta(days=n)).strftime("%d-%b-%Y")


PAST, NEAR, NEXT = _day(-7), _day(3), _day(10)


def _row(strike, expiry):
    leg = {"strikePrice": strike, "openInterest": 100, "changeinOpenInterest": 5,
           "totalTradedVolume": 7, "impliedVolatility": 12.5, "lastPrice": 50.0, "underlyingValue": 24010}
    return {"expiryDates": expiry, "CE": dict(leg), "PE": dict(leg)}   # v3: strike inside the legs


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


class _Nse:
    def __init__(self, ok=True):
        self.ok, self.urls = ok, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        if "/api/" not in url:
            return _Resp(200, {})
        if not self.ok:
            return _Resp(404, {})
        if "contract-info" in url:
            return _Resp(200, {"expiryDates": [PAST, NEAR, NEXT]})
        if "option-chain-v3" in url:
            expiry = url.split("expiry=")[1]
            return _Resp(200, {"records": {"underlyingValue": 24010,
                                           "data": [_row(k, expiry) for k in (23900, 24000, 24100)]}})
        return _Resp(404, {})


@pytest.fixture
def analyzer(tmp_path, monkeypatch):
    monkeypatch.setattr(oi, "CACHE_DIR", tmp_path)
    a = oi.OptionsOIAnalyzer()
    a._session = _Nse()
    return a


def test_uses_v3_and_picks_the_nearest_unexpired_expiry(analyzer):
    chain = analyzer.get_chain("NIFTY50")
    assert chain.expiry == NEAR and chain.atm_strike == 24000 and len(chain.strikes) == 3
    assert any("option-chain-v3" in u for u in analyzer._session.urls)
    assert not any("option-chain-indices" in u for u in analyzer._session.urls)


def test_second_expiry(analyzer):
    assert analyzer.get_chain("NIFTY", expiry_index=1).expiry == NEXT


def test_old_cache_is_not_served_when_nse_fails(analyzer, tmp_path):
    assert analyzer.get_chain("NIFTY")
    for f in tmp_path.iterdir():
        os.utime(f, (time.time() - 3600,) * 2)
    analyzer._session = _Nse(ok=False)
    assert analyzer.get_chain("NIFTY") is None


def test_cached_chain_keeps_its_real_fetch_time(analyzer, tmp_path):
    analyzer.get_chain("NIFTY")
    f = next(tmp_path.iterdir())
    raw = json.loads(f.read_text())
    raw["fetched_at"] = "2026-01-01T09:30:00"
    f.write_text(json.dumps(raw))
    assert analyzer.get_chain("NIFTY").fetched_at == "2026-01-01T09:30:00"


def test_logger_saves_both_expiries(analyzer, tmp_path):
    out = tmp_path / "log"
    assert oi_log.run(out, analyzer=analyzer, symbols=("NIFTY",), market_open=True) == 0
    rows = list(csv.DictReader(next(out.glob("NIFTY_*.csv")).open()))
    assert len(rows) == 6 and {r["expiry"] for r in rows} == {NEAR, NEXT}
    assert rows[0]["spot"] == "24010.0" and rows[0]["call_oi"] == "100"


def test_logger_records_failure_and_writes_no_data(analyzer, tmp_path):
    analyzer._session = _Nse(ok=False)
    out = tmp_path / "log"
    assert oi_log.run(out, analyzer=analyzer, symbols=("NIFTY",), market_open=True) == 1
    assert not list(out.glob("*.csv")) and "NIFTY" in (out / "failures.log").read_text()


def test_logger_skips_a_closed_market(analyzer, tmp_path):
    out = tmp_path / "log"
    assert oi_log.run(out, analyzer=analyzer, market_open=False) == 0
    assert not out.exists() and not analyzer._session.urls


def _chain(premium=50.0, put_far=100):
    now = datetime(2027, 1, 1, 10, 0)
    data = [{"expiryDates": "05-Jan-2027",
             "CE": {"strikePrice": k, "openInterest": 100, "lastPrice": premium},
             "PE": {"strikePrice": k, "openInterest": put_far if k == 23500 else 90, "lastPrice": premium}}
            for k in range(23500, 26501, 50)]
    raw = {"records": {"underlyingValue": 25000, "data": data, "timestamp": "01-Jan-2027 09:59:00"},
           "expiry": "05-Jan-2027"}
    return oi.OptionsOIAnalyzer()._parse_chain(raw, "NIFTY", 10), now


def test_pcr_and_max_pain_use_the_whole_chain():
    chain, _ = _chain(put_far=5000)
    assert len(chain.strikes) == 21 and len(chain.all_strikes) == 61
    assert chain.total_put_oi == 5000 + 90 * 60


def test_days_to_expiry():
    assert oi.days_to_expiry("05-Jan-2027", datetime(2027, 1, 1, 14, 52)) == 4
    assert oi.days_to_expiry("05-Jan-2027", datetime(2027, 1, 5, 10)) == 0


def test_action_blocks_a_lot_that_breaks_the_risk_limit():
    chain, now = _chain(premium=150.0)
    a = oi.build_action(chain, 10000, now, True)
    assert a["verdict"] == "NO TRADE" and a["side"] == "PE" and a["stop"] is None


def test_action_paper_trade_and_its_blockers():
    chain, now = _chain(premium=50.0)
    a = oi.build_action(chain, 100000, now, True)       # Rs 2,000 risk / 65 = 30.8 points
    assert a["verdict"] == "PAPER TRADE ONLY" and a["stop"] == 19.23
    assert oi.build_action(chain, 100000, now, False)["verdict"] == "NO TRADE"
    assert oi.build_action(chain, 100000, now + timedelta(minutes=30), True)["verdict"] == "NO TRADE"
    assert oi.page_payload(chain, 100000, now, True)["straddle"] == 100.0


def test_logger_keeps_an_older_files_columns(analyzer, tmp_path):
    path = tmp_path / f"NIFTY_{datetime.now():%Y-%m}.csv"
    path.write_text("time,expiry,spot\n", encoding="utf-8")
    oi_log.run(tmp_path, analyzer=analyzer, symbols=("NIFTY",), market_open=True)
    assert all(len(r) == 3 for r in csv.reader(path.open()))
