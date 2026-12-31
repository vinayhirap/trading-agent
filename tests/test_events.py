import json
from datetime import datetime

from src.events_calendar import IST, build

NOW = datetime(2027, 1, 1, 9, 0, tzinfo=IST)


def find(data, title):
    return [e for e in data["events"] if e["title"].startswith(title)]


def test_only_scheduled_upcoming_events_in_date_order(tmp_path):
    data = build(NOW, tmp_path)
    assert all(e["days_left"] >= 0 for e in data["events"])
    assert [e["date"] for e in data["events"]] == sorted(e["date"] for e in data["events"])
    assert find(data, "Market closed: Republic Day")[0]["date"] == "2027-01-26"
    assert any("Results dates are missing" in w for w in data["warnings"])


def test_us_times_are_shown_on_the_india_date_with_daylight_saving(tmp_path):
    fed = find(build(NOW, tmp_path), "US Fed")
    assert (fed[0]["date"], fed[0]["time"]) == ("2027-01-28", "00:30")      # winter
    assert (fed[1]["date"], fed[1]["time"]) == ("2027-03-17", "23:30")      # summer


def test_weekly_expiry_moves_for_a_holiday_and_skips_monthly_weeks(tmp_path):
    days = {(e["title"].split()[0], e["date"]) for e in build(NOW, tmp_path)["weekly"]}
    assert ("NIFTY", "2027-01-25") not in days and ("NIFTY", "2027-01-26") not in days   # monthly week
    assert ("NIFTY", "2027-02-09") in days                                                 # normal Tuesday
    assert ("SENSEX", "2027-01-07") in days


def test_results_of_held_shares_are_in_the_main_list(tmp_path):
    (tmp_path / "surveillance.json").write_text(json.dumps(
        {"events": {"day": "2026-12-31", "items": [["MINE", "2027-01-12"], ["OTHER", "2027-01-13"]]}}))
    (tmp_path / "angel_account.json").write_text(json.dumps({"holdings": [{"symbol": "MINE"}]}))
    data = build(NOW, tmp_path)
    assert find(data, "MINE results") and not find(data, "OTHER")
    assert data["results"][0]["title"] == "OTHER results"


def test_running_out_of_dates_is_said_on_the_page(tmp_path):
    late = build(datetime(2027, 3, 1, tzinfo=IST), tmp_path)
    assert any(w.startswith("RBI dates are listed only up to") for w in late["warnings"])
