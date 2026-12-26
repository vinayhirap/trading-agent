"""NSP failed its backtest (26 Dec 2026), so it must not push trade alerts by default."""
import pytest

from src.nsp.nsp_signal_engine import NSPSignalEngine


class Phone:
    def __init__(self):
        self.sent = []

    def send_once(self, key, ttl, message):
        self.sent.append(message)


def alert(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("NSP_ALERTS", raising=False)
    else:
        monkeypatch.setenv("NSP_ALERTS", value)
    engine = NSPSignalEngine.__new__(NSPSignalEngine)
    engine.telegram = Phone()
    engine._alert("BUY NIFTY50", "nsp:NIFTY50:BUY:bar")
    return engine.telegram.sent


@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_alerts_are_off_unless_explicitly_enabled(monkeypatch, value):
    assert alert(monkeypatch, value) == []


def test_owner_can_enable_them_for_paper_testing(monkeypatch):
    message = alert(monkeypatch, "1")[0]
    assert "PAPER ONLY" in message and "BUY NIFTY50" in message
