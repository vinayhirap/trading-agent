import base64
from datetime import date

import pandas as pd
import pytest

from src.portfolio import groww_api, history, prices

CSV = b"""Order history
Name,Me
Stock name,Symbol,ISIN,Type,Quantity,Value,Exchange,Exchange Order Id,Execution date and time,Order status
Abc Ltd,ABC,X,BUY,10,1000,NSE,1,05-01-2025 10:00 AM,Executed
Abc Ltd,ABC,X,BUY,10,2000,NSE,2,01-07-2026 10:00 AM,Executed
Abc Ltd,ABC,X,SELL,5,1000,NSE,3,02-07-2026 10:00 AM,Executed
Abc Ltd,ABC,X,BUY,99,1,NSE,4,02-07-2026 10:00 AM,Cancelled
"""
TODAY = date(2026, 12, 29)
ROW = {"symbol": "ABC", "quantity": 15, "price": 300}


def test_groww_file_is_read_day_first_and_cancelled_orders_skipped():
    trades = history.parse(CSV, "orders.csv")
    assert [(t["date"], t["side"], t["quantity"], t["price"]) for t in trades] == [
        ("2025-01-05", "BUY", 10, 100), ("2026-07-01", "BUY", 10, 200), ("2026-07-02", "SELL", 5, 200)]


def test_an_excel_file_is_read(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["Symbol", "Type", "Quantity", "Price", "Date"])
    book.active.append(["ABC", "BUY", 2, 50, "2025-03-04"])
    book.save(tmp_path / "o.xlsx")
    assert history.parse((tmp_path / "o.xlsx").read_bytes(), "o.xlsx")[0]["date"] == "2025-03-04"


@pytest.mark.parametrize("data", [b"a,b\n1,2\n", CSV + b"Abc,ABC,X,BUY,abc,1,NSE,5,01-01-2025,Executed\n"])
def test_an_unreadable_file_imports_nothing(data):
    with pytest.raises(ValueError):
        history.parse(data, "orders.csv")


def test_oldest_shares_are_sold_first_and_split_by_holding_period():
    out = history.summarise([ROW], history.parse(CSV, "o.csv"), TODAY)
    share = out["shares"]["ABC"]
    assert (share["long_quantity"], share["long_gain"], share["short_gain"]) == (5, 1000, 1000)
    assert share["next_long_date"] == "2027-07-02" and out["realised_long"] == 500
    assert out["xirr"] > 0 and out["unmatched"] == []
    assert out["tax_if_sold"] == pytest.approx(1000 * 0.20 * 1.04)


def test_a_quantity_that_does_not_match_gives_no_tax_figure():
    out = history.summarise([{**ROW, "quantity": 30}], history.parse(CSV, "o.csv"), TODAY)
    assert out["unmatched"] == ["ABC"] and out["shares"] == {} and out["tax_if_sold"] == 0


def test_same_day_round_trip_is_not_a_capital_gain():
    trades = [{"symbol": "A", "date": "2026-05-01", "side": s, "quantity": 5, "price": p}
              for s, p in (("BUY", 10), ("SELL", 20))]
    assert history.lots(trades)["A"] == {"held": [], "sold": [], "short": False}


def test_tax_exemption_and_loss_set_off():
    assert history.tax(0, 125_000) == 0
    assert history.tax(0, 225_000) == pytest.approx(100_000 * 0.125 * 1.04)
    assert history.tax(-50_000, 225_000) == pytest.approx(50_000 * 0.125 * 1.04)
    assert history.tax(1000, -5000) == pytest.approx(208)


def test_twelve_months_exactly_is_still_short_term():
    assert not history.is_long("2025-12-29", "2026-12-29") and history.is_long("2025-12-28", "2026-12-29")


def test_xirr_of_ten_percent_in_a_year():
    assert history.xirr([(date(2025, 1, 1), -100), (date(2026, 1, 1), 110)]) == 10.0


def test_import_replaces_and_can_be_cleared(monkeypatch, tmp_path):
    monkeypatch.setattr(history, "TRADES", tmp_path / "t.json")
    for _ in range(2):
        history.import_file(base64.b64encode(CSV).decode(), "o.csv", str.upper)
    assert len(history.load()) == 3
    history.clear()
    assert history.load() == []


@pytest.mark.parametrize("row,quantity,flagged", [
    ({"quantity": 10, "t1_quantity": 3, "demat_free_quantity": 7}, 10, False),
    ({"quantity": 10, "t1_quantity": 3, "demat_free_quantity": 10}, 13, False),
    ({"quantity": 10, "t1_quantity": 3, "demat_free_quantity": 5}, 10, True)])
def test_unsettled_shares_are_counted_once(monkeypatch, row, quantity, flagged):
    class Reply:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return {"status": "SUCCESS", "payload": self.payload}

    monkeypatch.setattr(groww_api, "credentials", lambda: ("t", "JBSWY3DPEHPK3PXP"))
    monkeypatch.setattr(groww_api.requests, "post", lambda *a, **k: Reply({"token": "x"}))
    monkeypatch.setattr(groww_api.requests, "get", lambda *a, **k: Reply(
        {"holdings": [{"trading_symbol": "A", "average_price": 1, **row}]}))
    held = groww_api.fetch_holdings()[0]
    assert held["quantity"] == quantity and ("t1_quantity" in held) == flagged


def test_a_bse_only_share_is_priced(monkeypatch):
    frame = pd.DataFrame({"close": [1.0]})
    monkeypatch.setattr(prices, "daily", lambda s, d, suffix=".NS": frame if suffix == ".BO" else pd.DataFrame())
    assert len(prices.holding_daily("BSEONLY", 10)) == 1


def test_old_portfolio_route_shows_no_price_as_missing(monkeypatch):
    from src.portfolio.groww_connector import GrowwConnector
    connector = GrowwConnector.__new__(GrowwConnector)
    connector._holdings = [{"symbol": "ABC", "quantity": 2, "avg_buy_price": 10}]
    monkeypatch.setattr(connector, "_fetch_live_prices", lambda symbols: {})
    out = connector.get_portfolio_with_live_prices()
    assert out.holdings[0].current_price is None and out.holdings[0].pnl is None
    assert out.source == "partial" and out.total_value == 0


@pytest.mark.parametrize("price,quantity,cost", [(76.79, 1, 6.48), (500, 2, 30.7), (2960, 6, 63.0)])
def test_groww_selling_cost(price, quantity, cost):
    from src.portfolio.fees import sell_cost
    assert sell_cost(price, quantity) == pytest.approx(cost, abs=0.6)


def test_missing_days_come_from_nse_then_bse(monkeypatch, tmp_path):
    days = pd.bdate_range("2026-12-21", periods=5)
    series = pd.DataFrame({k: [1.0, 2, 3] for k in ("open", "high", "low", "close", "volume")}, index=days[:3])
    bhav = pd.DataFrame([{"symbol": "ABC", "open": 4, "high": 4, "low": 4, "close": 4, "volume": 9}])
    monkeypatch.setattr(prices, "nse_day", lambda day, problems: bhav if day == days[3] else pd.DataFrame())
    bse = pd.DataFrame({k: [8.0, 5] for k in ("open", "high", "low", "close", "volume")}, index=days[3:])
    monkeypatch.setattr(prices, "daily", lambda s, d, suffix=".NS": bse)
    out = prices.fill_missing("ABC", series, days, set())
    assert list(out["close"]) == [1, 2, 3, 4, 5] and out["volume"].iloc[3] == 9
    assert out["volume"].isna().sum() == 1


def test_an_nse_refusal_is_reported_and_not_saved(monkeypatch, tmp_path):
    class Refused:
        status_code, content = 403, b""

    monkeypatch.setattr(prices, "CACHE", tmp_path)
    monkeypatch.setattr(prices.requests, "get", lambda *a, **k: Refused())
    problems = set()
    assert prices.nse_day(pd.Timestamp("2026-12-28"), problems).empty
    assert problems == {"NSE price file for 2026-12-28: HTTP 403"} and not list(tmp_path.iterdir())


def test_a_downloaded_nse_file_is_read_once(monkeypatch, tmp_path):
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("b.csv", "TckrSymb,SctySrs,ISIN,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal\n"
                            "ABC,EQ,X,1,2,1,1.5,100,150\n")
    calls = []

    class Reply:
        status_code, content = 200, buffer.getvalue()

    monkeypatch.setattr(prices, "CACHE", tmp_path)
    monkeypatch.setattr(prices.requests, "get", lambda *a, **k: calls.append(1) or Reply())
    for _ in range(2):
        assert prices.nse_day(pd.Timestamp("2026-12-28"), set())["close"].iloc[0] == 1.5
    assert len(calls) == 1


def test_a_price_one_session_old_is_named_in_a_warning():
    from src.portfolio import analysis
    days = pd.bdate_range("2025-01-01", periods=420)
    frame = pd.DataFrame({"close": 100.0, "volume": 1e6}, index=days)
    report = analysis.build([{"symbol": "ABC", "quantity": 1, "avg_buy_price": 90}],
                            lambda s, d: frame if s == "NIFTY50" else frame.iloc[:-1],
                            lambda s: {"info": {}, "quarter": None, "next_results": None, "news": []})
    assert report["rows"][0]["stale"] and report["day_change"] is None
    assert any(w.startswith("No close yet for ABC") for w in report["warnings"])
