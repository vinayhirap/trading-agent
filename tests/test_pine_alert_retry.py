"""A refused candle request must delay a Pine alert, not lose it."""
from datetime import datetime

import pytest

from web import pine_watch as pw

T = int(datetime(2027, 1, 1, 10, 0).timestamp() // 60 * 60)


class Stop(BaseException):
    pass


def test_alert_sent_after_a_failed_candle_request(monkeypatch, tmp_path):
    script = tmp_path / "s.pine"
    script.write_text("x")
    clock, sent, answers = [0.0], [], [None]
    candle = pw.closed_candle("NIFTY50", 5, datetime(2027, 1, 1, 10, 5, 10, tzinfo=pw.IST))

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 1, 10, 5, 10, tzinfo=pw.IST)

    def sleep(seconds):
        clock[0] += 40
        if clock[0] > 400:
            raise Stop

    monkeypatch.setattr(pw, "datetime", Now)
    monkeypatch.setattr(pw.time, "sleep", sleep)
    monkeypatch.setattr(pw.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(pw, "config", lambda: {"symbols": ["NIFTY50"], "timeframe": "5m", "cost": 15, "script": script})
    monkeypatch.setattr(pw, "_candles", lambda *a: answers.pop() if answers else [{"time": candle, "close": 100.0}])
    monkeypatch.setattr(pw, "run_script", lambda *a: {"ok": True, "levels": [], "marks": [{"time": candle, "text": "BUY"}]})
    monkeypatch.setattr(pw, "_send", lambda key, text: sent.append(key))
    with pytest.raises(Stop):
        pw._loop()
    assert sent == [f"pine:NIFTY50:5m:{candle}:BUY"]


def test_missed_candles_are_reported_up_to_three_back():
    sent = []
    watch = pw.Watch("NIFTY50", "5m", lambda key, text: sent.append(key.split(":")[3:]))
    out = {"levels": [], "marks": [{"time": 300 * n, "text": t} for n, t in ((1, "SELL"), (8, "BUY"), (10, "TP1"))]}
    watch.closed(out, 3000, 100.0, since=0)
    assert sent == [["2400", "BUY"], ["3000", "TP1"]]
