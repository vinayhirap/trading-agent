from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ephem")
from src.astro import backtest, engine  # noqa: E402
from src.astro.web import sessions  # noqa: E402


def test_known_sky():
    assert engine.features(date(2024, 4, 8))["tithi"] == 30          # solar eclipse: new moon
    assert engine.features(date(2024, 4, 10))["mercury_retro"]
    assert engine.features(date(2024, 1, 12))["sun_sign"] == "Dhanu"
    assert engine.features(date(2024, 1, 17))["sun_sign"] == "Makara"  # Makar Sankranti passed


def test_rahu_kaal_monday_is_second_eighth():
    h = engine.day_hours(date(2024, 4, 8))
    start, end = h["rahu_kaal"]
    assert start > h["sunrise"] and 80 < (end - start).seconds / 60 < 100
    assert h["horas"][0]["lord"] == "Moon"


def test_sessions_skip_closed_days():
    days = sessions(datetime(2026, 12, 24, 16, 0), 3)
    assert days[0] == date(2026, 12, 28)


def test_reading_never_sees_prices():
    idx = pd.bdate_range("2024-01-01", periods=30)
    a = pd.DataFrame({"open": 100.0, "close": np.arange(30) + 100.0}, index=idx)
    b = a.assign(close=a["close"][::-1].to_numpy())
    assert backtest.build(a)["score"].equals(backtest.build(b)["score"])


def test_costs_reduce_returns():
    flat = np.zeros(252)
    every_other = np.arange(252) % 2 == 0
    assert backtest.long_flat(flat, every_other)["cagr"] < -20
    assert backtest.long_flat(flat, np.ones(252, bool))["cagr"] < 0


def test_walk_forward_trains_only_on_earlier_years():
    from src.astro import ml

    class Spy:
        def fit(self, x, y):
            self.last = x.max()

        def predict(self, x):
            assert x.min() > self.last
            return np.ones(len(x), bool)

    years = np.repeat(np.arange(2000, 2008), 5)
    hit, base, days = ml.walk_forward(Spy(), years.reshape(-1, 1), np.ones(40, bool), years)
    assert (hit, base, days) == (100.0, 100.0, 20)


def test_outlook_uses_no_later_prices_and_keeps_its_record():
    from src.astro import outlook

    idx = pd.bdate_range("2023-01-02", periods=300)
    close = pd.Series(np.linspace(100, 160, 300) + np.sin(np.arange(300)) * 5, index=idx)
    changed = close.copy()
    changed.iloc[250:] *= 0.5
    scores = np.zeros(300)
    for name in ("200-day trend", "momentum"):
        a, b = outlook.signals(close, scores, 5)[name], outlook.signals(changed, scores, 5)[name]
        assert (a[:250] == b[:250]).all()

    first = outlook.run(close.iloc[:280].to_frame("close"))
    later = outlook.run(close.to_frame("close"), first["log"])
    kept = later["log"][:len(first["log"])]
    assert [x["signal"] for x in kept] == [x["signal"] for x in first["log"]]
    assert all(x["move"] is not None for x in kept if x["horizon"] == "1 day")


def test_nothing_is_recorded_live_after_its_session_opened():
    from src.astro import outlook

    idx = pd.bdate_range(end="2026-12-24", periods=300)
    bars = pd.DataFrame({"close": np.linspace(100, 160, 300) + np.sin(np.arange(300)) * 5}, index=idx)
    assert outlook.run(bars, now=datetime(2026, 12, 28, 9, 0))["log"]
    assert outlook.run(bars, now=datetime(2026, 12, 28, 9, 30))["log"] == []


def test_us_inputs_come_only_from_earlier_dates():
    from src.astro import drivers

    idx = pd.bdate_range("2015-01-01", periods=2000)
    rng = np.random.default_rng(1)
    us = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (2000, 3)), axis=0), index=idx, columns=drivers.US)
    later = us.copy()
    later.loc[idx[1000]:] *= rng.uniform(0.5, 1.5, (1000, 3))
    a, b = drivers.features(idx, us, idx), drivers.features(idx, later, idx)
    assert (a[:1001] == b[:1001]).all()

    # NIFTY made to open in the direction of the previous US day: the study must find it
    lead = np.r_[0, us["^GSPC"].pct_change().fillna(0).to_numpy()[:-1]]
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, 2000))
    bars = pd.DataFrame({"open": np.r_[100, close[:-1]] * (1 + lead / 2), "close": close}, index=idx)
    now = datetime.combine(pd.bdate_range(idx[-1], periods=2)[1].date(), datetime.min.time()).replace(hour=8)
    got = drivers.run(bars, us, now=now)
    assert got["rows"][0]["hit"] > 90 and len(got["log"]) == 1


def test_windows_follow_the_sky_and_only_new_sessions_are_scored():
    from src.astro import slots

    w = slots.windows(date(2026, 12, 28))
    assert w[0][0] == datetime(2026, 12, 28, 9, 15) and w[-1][1] == datetime(2026, 12, 28, 15, 30)
    assert all(a[1] == b[0] for a, b in zip(w, w[1:])) and any(x[3] for x in w)
    model = {"intercept": 1.0, "weights": {}, "trained_to": "2026-12-24"}
    idx = pd.date_range("2026-12-28 09:15", "2026-12-28 15:25", freq="5min")
    bars = pd.DataFrame({"open": np.arange(len(idx)) + 1.0, "close": np.arange(len(idx)) + 2.0}, index=idx)
    got = slots.forward(model, bars)
    assert got["calls"] == len(w) and got["hit"] == 100.0
    assert slots.forward(model, bars.iloc[:0], got["seen"])["calls"] == len(w)


def test_range_holds_about_eight_in_ten_without_later_prices():
    from src.astro import outlook

    idx = pd.bdate_range("2015-01-01", periods=2500)
    close = pd.Series(10_000 * np.cumprod(1 + np.random.default_rng(3).normal(0, 0.01, 2500)), index=idx)
    full = outlook.ranges(close)
    assert all(70 < r["held_all"] < 90 and r["low"] < close.iloc[-1] < r["high"] for r in full)
    changed = close.copy()
    changed.iloc[2000:] *= np.linspace(1, 3, 500)
    assert outlook.ranges(close.iloc[:2000]) == outlook.ranges(changed.iloc[:2000])
    assert outlook.ranges(close.iloc[:2000])[0]["pct"] != outlook.ranges(changed)[0]["pct"]


def test_a_call_to_a_day_with_no_session_is_still_settled():
    from src.astro import outlook

    idx = pd.bdate_range("2026-12-01", "2027-02-10")
    close = pd.Series(np.arange(len(idx)) + 100.0, index=idx).drop(pd.Timestamp("2027-01-18"))
    entry = {"asof": "2027-01-15", "horizon": "1 day", "method": "momentum", "signal": "UP",
             "to": "2027-01-18", "start": 100.0, "move": None}
    early = [dict(entry)]
    outlook.settle(early, close[:"2027-01-20"])       # too soon to know the day will never arrive
    assert early[0]["move"] is None
    outlook.settle([entry], close)
    assert entry["to"] == "2027-01-19" and entry["move"] > 0
    scored = next(r for r in outlook.record([entry]) if (r["horizon"], r["method"]) == ("1 day", "momentum"))
    assert (scored["finished"], scored["right"], scored["always_up"]) == (1, 1, 1)


def test_session_review_scores_each_call_against_the_move():
    from src.astro import outlook, slots

    idx = pd.bdate_range(end="2026-12-28", periods=900)
    close = 25_000 + np.sin(np.arange(900)) * 100
    close[-2:] = 25_280.4, 25_352.0
    log = [{"asof": "2026-12-24", "horizon": "1 day", "method": "momentum", "signal": "DOWN",
            "to": "2026-12-28", "start": 25_280.4, "move": 0.28}]
    got = outlook.review(pd.DataFrame({"open": close, "close": close}, index=idx), log)
    assert got["move"] == 0.28 and got["calls"] == [{"method": "momentum", "said": "DOWN", "right": False}]
    assert got["reading"] == {"said": "DOWN", "score": -1.5, "right": False}
    assert got["range"]["inside"]

    at = pd.date_range("2026-12-28 09:15", "2026-12-28 15:25", freq="5min")
    bars = pd.DataFrame({"open": np.arange(len(at)) + 1.0, "close": np.arange(len(at)) + 2.0}, index=at)
    model = {"intercept": 1.0, "weights": {}, "trained_to": "2026-12-24"}
    rows = slots.review(model, bars, date(2026, 12, 28))
    assert len(rows) == len(slots.windows(date(2026, 12, 28))) and all(r["right"] and r["said"] == "UP" for r in rows)


def test_almanac_names_and_stale_report():
    from src.astro import web

    assert web.tithi_name(20) == "Krishna Panchami" and web.tithi_name(30).startswith("Amavasya")
    day = date(2026, 12, 28)
    p = web.panchang(day, engine.day_hours(day))
    assert p["tithi"] == "Krishna Panchami" and p["nakshatra"] == "Magha" and p["sunrise"] == "07:09"
    assert web.last_finished(datetime(2026, 12, 28, 16, 0)) == date(2026, 12, 24)
    assert web.last_finished(datetime(2026, 12, 28, 17, 0)) == day


def test_vix_sizes_only_the_week_range_and_only_when_current():
    from src.astro import outlook

    idx = pd.bdate_range("2015-01-01", periods=2000)
    close = pd.Series(10_000 * np.cumprod(1 + np.random.default_rng(5).normal(0, 0.01, 2000)), index=idx)
    vix = pd.Series(np.random.default_rng(6).uniform(10, 30, 2000), index=idx)
    plain, got = outlook.ranges(close), outlook.ranges(close, vix)
    assert [r["based_on"] for r in got] == ["recent price swings", "India VIX", "recent price swings"]
    assert got[0] == plain[0] and got[2] == plain[2] and got[1]["low"] != plain[1]["low"]
    assert outlook.ranges(close, vix.iloc[:-1]) == plain                      # yesterday's VIX is not today's
    later = vix.copy()
    later.iloc[1500:] *= 3
    assert outlook.ranges(close.iloc[:1500], vix) == outlook.ranges(close.iloc[:1500], later)


def test_range_methods_never_see_later_prices():
    from src.astro import vol

    idx = pd.bdate_range("2014-01-01", periods=1800)
    rng = np.random.default_rng(7)
    c = 10_000 * np.cumprod(1 + rng.normal(0, 0.01, 1800))
    bars = pd.DataFrame({"open": c, "high": c * 1.008, "low": c * 0.992, "close": c}, index=idx)
    vix = pd.Series(rng.uniform(10, 30, 1800), index=idx)
    changed, later = bars.copy(), vix.copy()
    changed.iloc[1400:] *= 1.5
    later.iloc[1400:] *= 3
    for n in (1, 5):
        a, b = vol.scales(bars, vix, n), vol.scales(changed, later, n)
        for m in vol.METHODS:
            x = vol.half_width(bars["close"], a[m], n).iloc[:1400]
            y = vol.half_width(changed["close"], b[m], n).iloc[:1400]
            assert np.allclose(x, y, equal_nan=True), (n, m)
