import numpy as np
import pandas as pd

from src.ml import data, engine
from src.ml.features import STOCK, forward_returns, stock_features


def frame(n=600, seed=1, start="2018-01-01"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    vol = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame({"date": pd.bdate_range(start, periods=n), "series": "EQ", "open": close * 0.999,
                         "high": close * 1.01, "low": close * 0.99, "close": close, "raw_close": close,
                         "volume": vol, "turnover": vol * close, "trades": vol / 10, "deliv_pct": 50.0})


def test_features_do_not_see_the_future():
    df = frame()
    full, cut = stock_features(df).iloc[:400], stock_features(df.iloc[:400].copy())
    pd.testing.assert_frame_equal(full[STOCK], cut[STOCK])


def test_forward_return_enters_next_open_and_leaves_unfinished_windows_empty():
    df = frame(30)
    cal = pd.DatetimeIndex(df["date"])
    f = forward_returns(df, cal, [10])
    assert np.isclose(f["fwd10"].iloc[0], df["close"].iloc[10] / df["open"].iloc[1] - 1)
    assert f["fwd10"].iloc[-10:].isna().all()


def test_delisted_stock_exits_at_its_last_close():
    cal = pd.DatetimeIndex(pd.bdate_range("2018-01-01", periods=40))
    df = frame(15)
    f = forward_returns(df, cal, [10])
    assert np.isclose(f["fwd10"].iloc[10], df["close"].iloc[-1] / df["open"].iloc[11] - 1)


def test_splice_leaves_no_gap_after_a_later_split():
    old = frame(10).drop(columns=["series"])
    new = frame(12).drop(columns=["series"])
    new[["open", "high", "low", "close"]] /= 2       # the newer source has applied a 1:1 bonus
    new["adj_factor"] = 1.0
    joined = data.splice(old, new)
    assert len(joined) == 12
    assert np.allclose(joined["close"], new["close"])


def test_splice_refuses_without_a_shared_day():
    old = frame(10)
    assert data.splice(old, frame(5, start="2020-01-01").assign(adj_factor=1.0)) is old


def test_walk_forward_trains_only_on_finished_windows(monkeypatch):
    cal = pd.DatetimeIndex(pd.bdate_range("2006-01-02", "2013-12-31"))
    dates = cal[::5]
    panel = pd.DataFrame({"date": np.repeat(dates, 60), "symbol": np.tile(np.arange(60), len(dates))})
    rng = np.random.default_rng(0)
    for c in engine.FEATURES:
        panel[c] = rng.random(len(panel))
    panel["in_universe"] = True
    panel["fwd65"] = rng.normal(0, 0.1, len(panel))
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(panel.loc[X.index, "date"].max())
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(engine, "make_model", Spy)
    engine.walk_forward(panel, cal, 65, first_year=2012)
    for year, last in zip((2012, 2013), seen):
        assert cal[cal.searchsorted(last) + 65] < pd.Timestamp(f"{year}-01-01")


def test_costs_bite_harder_on_small_trades():
    assert engine.cost_fraction(3000) > engine.cost_fraction(30000) > 0


def test_ledger_records_one_set_of_calls_a_week(tmp_path):
    cal = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=30))
    path = tmp_path / "ledger.csv"
    for day in cal[:11]:
        new = pd.DataFrame([(day, "swing", "A", 1)], columns=["asof", "horizon", "symbol", "rank"])
        engine.update_ledger(new, {}, cal, 0.01, path)
    assert len(pd.read_csv(path)) == 3          # days 0, 5 and 10


def test_auto_update_carries_on_and_records_a_failed_step(tmp_path):
    from scripts import auto_ml
    steps = (("bad", ["-c", "raise SystemExit(1)"], 30), ("good", ["-c", "print('ran')"], 30))
    result = auto_ml.run(steps, tmp_path / "status.json", tmp_path / "auto.log")
    assert result["failed"] == ["bad"]
    assert "ran" in (tmp_path / "auto.log").read_text()


def test_holding_rules():
    from src.ml import strategy
    day = pd.DataFrame({"symbol": list("ABCDEFGHIJKLMNOPQRST"), "score": np.arange(20, 0, -1.0),
                        "vol": [0.9] + [0.1] * 19, "breadth": 0.7})
    assert strategy.pick(day, [], {"n": 3}) == ["A", "B", "C"]
    assert strategy.pick(day, [], {"n": 3, "calm": True}) == ["B", "C", "D"]
    assert strategy.pick(day, ["B", "Z"], {"n": 3, "keep": True}) == ["B", "A", "C"]
    assert strategy.pick(day.assign(breadth=0.3), ["A"], {"n": 3, "market": True}) == []


def test_saved_ml_page_has_the_shared_layout():
    from scripts import build_ml_page
    html = build_ml_page.render()
    assert 'class="sidebar"' in html and 'id="ml-tabs"' in html
    assert html.index("/static/ml/common.js") < html.index("ML.load()")


def test_only_confirmed_demergers_are_applied(tmp_path):
    (tmp_path / "actions").mkdir()
    day = pd.Timestamp("2020-06-01")
    pd.DataFrame({"symbol": ["A", "C"], "ex_date": [day, day], "type": ["SCHEME", "SPLIT"]}) \
        .to_parquet(tmp_path / "actions" / "actions.parquet")
    pd.DataFrame({"symbol": ["A", "B", "C"], "date": [day] * 3, "issue": "adjusted_move",
                  "snapshot": [0.6, 0.6, 1.0], "store": [1.0, 1.0, 0.1], "in_universe": True}) \
        .to_csv(tmp_path / "snapshot_check.csv", index=False)
    assert list(data.demergers(tmp_path, tmp_path)) == ["A"]


def test_demerger_adjustment_changes_only_the_missed_move():
    df = pd.DataFrame({"date": pd.bdate_range("2020-05-28", periods=4), "open": [100, 100, 60, 61.0],
                       "high": [100, 100, 60, 61.0], "low": [100, 100, 60, 61.0],
                       "close": [100, 100, 60, 61.0], "volume": 10.0})
    events = [(df["date"][2], 0.6, 0.6)]
    assert data.adjust_demergers(df, events) == 1
    assert np.allclose(df["close"], [60, 60, 60, 61])
    assert data.adjust_demergers(df, events) == 0          # already corrected: not applied twice


def test_live_rule_record_waits_for_the_period_keeps_winners_and_never_rewrites(tmp_path):
    from src.ml import strategy
    cal = pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=40))
    names = [f"S{i}" for i in range(60)]
    now = pd.DataFrame({"symbol": names, "score": np.arange(60, 0, -1.0), "vol": 0.1, "breadth": 0.7})
    closes = {n: pd.Series(np.linspace(100, 140, 40), index=cal) for n in names}
    path = tmp_path / "rules.csv"
    first = strategy.live_update(path, now, "swing", 10, 0.01, closes, cal[:20])
    assert first["top3_keep"]["closed"] == 0 and len(first["top3_keep"]["holdings"]) == 3
    written = pd.read_csv(path)
    strategy.live_update(path, now, "swing", 10, 0.01, closes, cal[:25])           # not due yet
    assert len(pd.read_csv(path)) == len(written)

    later = now.assign(score=now["score"].where(~now["symbol"].isin(["S0"]), 56.5))   # S0 slips to 4th or 5th
    out = strategy.live_update(path, later, "swing", 10, 0.01, closes, cal[:30])
    assert out["top3_keep"]["closed"] == 1 and out["top3"]["closed"] == 1
    held = lambda k: {x["symbol"] for x in out[k]["holdings"]}
    assert "S0" in held("top3_keep") and "S0" not in held("top3")
    expected = closes["S0"].iloc[29] / closes["S0"].iloc[20] - 1 - 0.01
    assert np.isclose(out["top3"]["total_pct"], expected * 100, atol=0.06)
    pd.testing.assert_frame_equal(pd.read_csv(path).iloc[:len(written)], written)


SAMPLE = """SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER
AAA, EQ, 28-Oct-2026, 10, 10, 11, 9, 10, 10, 10, 1000, 0.1, 50, 600, 60.00
BBB, BE, 28-Oct-2026, 10, 10, 11, 9, 10, 10, 10, 1000, 0.1, 7, -, -
"""


def test_delivery_files_fill_only_the_empty_days(tmp_path):
    from src.ml import delivery

    class Session:
        def __init__(self):
            self.asked = 0

        def get(self, url, timeout):
            self.asked += 1
            ok = url.endswith("sec_bhavdata_full_28102026.csv")
            return type("R", (), {"status_code": 200, "text": SAMPLE if ok else "<html>busy</html>"})()

    days = [pd.Timestamp("2026-10-28"), pd.Timestamp("2026-10-29")]
    session = Session()
    got = delivery.update(days, tmp_path, session, pause=0, log=lambda _: None)
    assert got == {"downloaded": 1, "failed": 1} and not (tmp_path / "20261029.csv").exists()
    delivery.update(days[:1], tmp_path, session, pause=0)
    assert session.asked == 2                                     # a saved day is not fetched again

    df = pd.DataFrame({"date": pd.to_datetime(["2026-10-27", "2026-10-28"]), "series": "EQ",
                       "trades": [10.0, np.nan], "deliv_pct": [40.0, np.nan]})
    out = delivery.fill(df, delivery.load(tmp_path)["AAA"])
    assert list(out["trades"]) == [10, 50] and list(out["deliv_pct"]) == [40, 60]


def test_stop_sells_at_the_next_close_and_stays_out():
    from src.ml import strategy
    path, sold = strategy.apply_stop(np.array([1.0, 0.95, 0.89, 0.85, 1.2]), 0.10)
    assert sold and list(path) == [1.0, 0.95, 0.89, 0.85, 0.85]
    same, sold = strategy.apply_stop(np.array([1.0, 0.95]), 0.10)
    assert not sold and list(same) == [1.0, 0.95]


def test_risk_rule_variant_is_reported_but_never_chosen():
    from src.ml import strategy
    safe = strategy.VARIANTS["safe"]
    assert safe["later_addition"] and np.isclose(safe["weight"] * safe["stop"], 0.02)      # 2% at risk
