import json

import pytest

from src.analysis import fii_dii_tracker as f


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "DATA_DIR", tmp_path)
    monkeypatch.setattr(f, "OLD_HISTORY", tmp_path / "none")
    return tmp_path


@pytest.mark.parametrize("text", ['{"a": 1}', "[1, 2]", "nonsense"])
def test_a_damaged_history_file_gives_no_rows_instead_of_an_error(folder, text):
    (folder / "history.json").write_text(text)
    assert f.FIIDIITracker().rows() == []


def test_nse_is_asked_without_holding_the_lock(monkeypatch):
    import threading
    free = []

    def fetch(self):
        t = threading.Thread(target=lambda: free.append(f._lock.acquire(blocking=False) and not f._lock.release()))
        t.start()
        t.join()

    monkeypatch.setattr(f.FIIDIITracker, "fetch", fetch)
    f.FIIDIITracker().get_latest(force_refresh=True)
    assert free == [True]


def row(day, fii):
    return f.make_row(day, None, None, fii, None, None, -fii, "nse")


def test_series_counts_missing_days_and_streak_has_a_total():
    stats = f.summarise([row("2026-12-31", 300), row("2026-12-30", 200), row("2026-12-28", -50)])
    assert [r[0] for r in stats["series"]] == ["2026-12-28", "2026-12-30", "2026-12-31"]
    assert [r[3] for r in stats["series"]] == [0, 1, 0]
    assert stats["streak_total"]["fii"] == 500
    assert stats["rank"]["fii"] is None


def test_only_a_typed_day_can_be_deleted(folder):
    tracker = f.FIIDIITracker()
    tracker.save([row("2026-12-31", 300), f.make_row("2026-12-30", None, None, 1, None, None, 1, "manual")])
    with pytest.raises(ValueError):
        tracker.delete_manual("2026-12-31")
    tracker.delete_manual("2026-12-30")
    assert [r.date for r in tracker.rows()] == ["2026-12-31"]
