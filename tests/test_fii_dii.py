from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

import src.analysis.fii_dii_tracker as t

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 27, 16, 0, tzinfo=IST)          # a Sunday; last session Thu 24 Dec


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DATA_DIR", tmp_path)
    monkeypatch.setattr(t, "OLD_HISTORY", tmp_path / "old.json")
    monkeypatch.setitem(t._state, "tried", 0.0)
    monkeypatch.setitem(t._state, "error", "")
    calls = []
    monkeypatch.setattr(t.FIIDIITracker, "fetch", lambda self: calls.append(1))
    return calls


def reply(day="24-Dec-2026", **change):
    rows = [{"category": "DII", "date": day, "buyValue": "14492.91", "sellValue": "12281.71", "netValue": "2211.2"},
            {"category": "FII/FPI", "date": day, "buyValue": "7,177.25", "sellValue": "9032.4", "netValue": "-1855.15"}]
    rows[1].update(change)
    return rows


def add(day, fii=100.0, source="nse"):
    t.FIIDIITracker().save([t.make_row(day, None, None, fii, None, None, -fii, source, NOW)])


def test_real_reply_is_read():
    row = t.parse_nse(reply(), NOW)
    assert (row.date, row.fii_net_cr, row.dii_net_cr) == ("2026-12-24", -1855.15, 2211.2)


@pytest.mark.parametrize("bad", [
    reply()[:1], reply(date="23-Dec-2026"), reply(netValue="-99"), reply(buyValue="-"),
    reply(day="bad"), reply(day="26-Dec-2026"), {}])
def test_bad_reply_is_not_saved(bad):
    with pytest.raises(ValueError):
        t.parse_nse(bad, NOW)


def test_dates_due():
    assert t.latest_due(NOW, 19) == date(2026, 12, 24)                      # holiday and weekend skipped
    assert t.latest_due(datetime(2026, 12, 28, 16, tzinfo=IST), 19) == date(2026, 12, 24)
    assert t.latest_due(datetime(2026, 12, 28, 19, tzinfo=IST), 19) == date(2026, 12, 28)
    assert t.is_trading_day(date(2026, 11, 8))


def test_no_request_when_current_and_one_per_interval_when_not(store):
    add("2026-12-24")
    for _ in range(3):
        assert not t.FIIDIITracker().get_latest(now=NOW).extra["behind"]
    assert store == []
    later = datetime(2026, 12, 28, 20, tzinfo=IST)
    for _ in range(3):
        assert t.FIIDIITracker().get_latest(now=later).extra["behind"]
    assert store == [1]


def test_old_manual_entry_is_not_shown_as_latest():
    add("2026-12-24")
    t.FIIDIITracker().add_manual_entry(1, 2, 3, 4, "2026-11-17")
    assert t.FIIDIITracker().get_latest(now=NOW).date == "2026-12-24"
    assert [r.date for r in t.FIIDIITracker().rows()] == ["2026-12-24", "2026-11-17"]


@pytest.mark.parametrize("args", [(1, 2, 0, 0, "2026-12-24"), (1, 2, 3, 4, "2026-12-26"), (1, 2, 3, 4, "2099-01-01")])
def test_manual_entry_is_checked(args):
    with pytest.raises(ValueError):
        t.FIIDIITracker().add_manual_entry(*args)


def test_typed_or_imported_figures_never_replace_nse():
    add("2026-12-24", 100)
    with pytest.raises(ValueError):
        t.FIIDIITracker().add_manual_entry(1, 2, 3, 4, "2026-12-24")
    add("2026-12-24", 5, "import")
    assert t.FIIDIITracker().rows()[0].fii_net_cr == 100


def test_totals_need_an_unbroken_run():
    days = ["2026-12-24", "2026-12-23", "2026-12-22", "2026-12-21", "2026-12-17"]   # 18th missing
    for d in days:
        add(d)
    s = t.summarise(t.FIIDIITracker().rows())
    assert s["unbroken_days"] == 4 and s["windows"]["5"]["fii"] is None
    assert s["streak"]["fii"] == {"buying": True, "days": 4, "at_least": True}
    add("2026-12-18", -50)
    s = t.summarise(t.FIIDIITracker().rows())
    assert s["windows"]["5"]["fii"] == 350 and s["streak"]["fii"] == {"buying": True, "days": 4, "at_least": False}
    assert s["months"][0]["days"] == 6 and s["months"][0]["trading_days"] == 18


def test_import(tmp_path):
    from scripts.fii_dii_import import run
    add("2026-12-24", 100)
    f = tmp_path / "h.csv"
    f.write_text("date,fii_buy,fii_sell,fii_net,dii_buy,dii_sell,dii_net\n"
                 "24-Dec-2026,,,7,,,-100\n23-Dec-2026,,,5,,,6\n26-Dec-2026,,,1,,,1\n")
    assert run(f) == {"stored": 1, "rejected": 1, "match_nse": 0, "differ_from_nse": ["2026-12-24"]}


def test_damaged_file_is_set_aside(tmp_path):
    (tmp_path / "history.json").write_text("[{")
    assert t.FIIDIITracker().rows() == []
    assert (tmp_path / "history.json.bad").exists()
