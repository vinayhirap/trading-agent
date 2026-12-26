import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from src.data import nse_store as ns

OLD_HEAD = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,"
NEW_HEAD = ("TradDt,Sgmt,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
            "PrvsClsgPric,TtlTradgVol,TtlTrfVal")


def _zip(path, name, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, text)


def _old(rows):
    return "\n".join([OLD_HEAD] + [f"{s},EQ,{p},{p},{p},{p},{p},{p},100,{p * 100},x,5,{i}," for s, p, i in rows])


def _new(rows):
    return "\n".join([NEW_HEAD] + [f"x,CM,{i},{s},EQ,{p},{p},{p},{p},{p},100,{p * 100}" for s, p, i in rows])


@pytest.mark.parametrize("text,factor", [
    ("BONUS 1:1", 0.5), ("BON 1:2", 2 / 3), ("FV SPLIT RS.10/- TO RE.1/-", 0.1),
    ("FVSPLT FRM RS 10 TO RS 2", 0.2), ("CONSOLIDATION RS 1 TO RS 10", 10.0),
    ("BONUS 1:1 / FV SPLIT RS 10 TO RS 5", 0.25), ("DIVIDEND RS 5 PER SHARE", 1.0),
    ("BONUS DEBENTURES 1:1", 1.0), ("FACE VALUE SPLIT", None),
])
def test_price_factor(text, factor):
    got = ns.price_factor(text)
    assert got is None if factor is None else got == pytest.approx(factor)


def test_urls_switch_format():
    assert ns.bhav_url(date(2024, 7, 5)).endswith("/2024/JUL/cm05JUL2024bhav.csv.zip")
    assert ns.bhav_url(date(2024, 7, 8)).endswith("BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip")


def test_build_adjusts_links_and_keeps_delisted(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # 5 Jul old format; 8 Jul new format with a 10->2 split (new ISIN) and a rename
    _zip(raw / "bhav_20240705.zip", "a.csv",
         _old([("SPLITCO", 1000, "INE1"), ("OLDNAME", 50, "INE2"), ("GONE", 10, "INE3")]))
    _zip(raw / "bhav_20240708.zip", "b.csv",
         _new([("SPLITCO", 202, "INE1X"), ("NEWNAME", 51, "INE2")]))
    _zip(raw / "pr_20240705.zip", "bc050724.csv",
         "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
         "EQ,SPLITCO,Split Co, Ltd,08/07/2024,,,08/07/2024,,,FVSPLT FRM RS 10 TO RS 2\n"
         "EQ,NEWNAME,New Name Ltd,08/07/2024,,,08/07/2024,,,BONUS 1:1\n")
    result = ns.build(tmp_path)
    df = ns.load_prices(data_dir=tmp_path)

    split = df[df["symbol"] == "SPLITCO"].sort_values("date")
    assert split["sid"].nunique() == 1
    assert list(split["close"]) == [200, 202]                       # no false 80% fall
    assert df[df["symbol"] == "OLDNAME"]["sid"].iat[0] == df[df["symbol"] == "NEWNAME"]["sid"].iat[0]
    assert "GONE" in set(df["symbol"])                              # delisted stays
    assert df[df["symbol"] == "OLDNAME"]["close"].iat[0] == 50      # bonus not confirmed by price
    assert result["actions"] == {"applied": 1, "unconfirmed": 1}
    assert "action_unconfirmed" in result["issues"]


def test_reused_symbol_after_long_gap_is_a_new_company():
    p = pd.DataFrame({"symbol": ["A", "A"], "isin": ["X", "Y"],
                      "date": pd.to_datetime(["2018-01-01", "2022-01-01"])})
    assert ns.assign_ids(p).nunique() == 2


class _Reply:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content


class _Session:
    def __init__(self, code=200):
        buf = io.BytesIO()
        _zip(buf, "a.csv", "x")
        self.code, self.body, self.calls = code, buf.getvalue(), 0

    def get(self, url, timeout):
        self.calls += 1
        return _Reply(self.code, self.body)


def test_download_resumes_and_remembers_holidays(tmp_path):
    s = _Session()
    ns.download(date(2024, 1, 1), date(2024, 1, 2), tmp_path, s, pause=0)
    assert s.calls == 4
    ns.download(date(2024, 1, 1), date(2024, 1, 2), tmp_path, s, pause=0)
    assert s.calls == 4
    closed = _Session(404)
    for _ in range(2):
        ns.download(date(2024, 1, 6), date(2024, 1, 6), tmp_path, closed, pause=0)
    assert closed.calls == 1


def test_download_stops_when_refused(tmp_path):
    with pytest.raises(ns.Blocked):
        ns.download(date(2024, 1, 1), date(2024, 1, 3), tmp_path, _Session(403), pause=0)


def test_reads_real_nse_action_rows_with_iso_dates(tmp_path):
    # layout copied from PR241226.zip
    _zip(tmp_path / "pr.zip", "bc24122026.csv",
         "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
         "EQ,ABC,Abc Ltd,2026-12-10,,,2026-12-10,,,BONUS 4:1\n"
         "EQ,XYZ,Xyz Ltd,11/12/2026,,,11/12/2026,,,BONUS 1:1\n")
    got = ns.parse_actions(tmp_path / "pr.zip")
    assert list(got["ex_date"]) == [pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11")]


def _series(before, after):
    return pd.DataFrame({"symbol": "BOSCH", "sid": 0, "open": [before, after], "close": [before, after],
                         "date": pd.to_datetime(["2026-12-22", "2026-12-23"])})


def _acts(*purposes):
    return pd.DataFrame({"symbol": "BOSCH", "ex_date": pd.Timestamp("2026-12-23"), "purpose": list(purposes)})


def test_split_and_bonus_on_one_day_are_applied_together():
    prices, log = ns.adjust(_series(1000.0, 51.4), _acts("FVSPLT FRM RS 10 TO RS 2", "BONUS 3:1"))
    assert prices["adj_factor"].iat[0] == pytest.approx(0.05)
    assert list(log["status"]) == ["applied", "applied"]


def test_combined_row_is_not_counted_twice():
    prices, log = ns.adjust(_series(1000.0, 500.0),
                            _acts("BONUS 1:1", "BONUS  1:1", "BONUS 1:1 / AGM"))
    assert prices["adj_factor"].iat[0] == pytest.approx(0.5)
    assert len(log) == 1


@pytest.mark.parametrize("text,factor", [   # wording copied from real 2016-17 files
    ("BON 4:1/SPLIT RS.10TORS.5", 0.1), ("DIV-RS6/SPLIT RS 10TORE 1", 0.1),
    ("FIN DIV RS 6+SPL DIV RS 4", 1.0), ("AGM/DIV-RS2.30+SPL-RS1.20", 1.0),
    ("REISSUE-BOND CERTIFICATE", 1.0), ("BUYBACK OF BONDS", 1.0), ("DEMERGER/FV SPL/CAP REDTN", None),
])
def test_price_factor_real_wording(text, factor):
    got = ns.price_factor(text)
    assert got is None if factor is None else got == pytest.approx(factor)


@pytest.mark.parametrize("text,factor", [
    ("AGM/FV SPLT FRM 10 TO 1", 0.1), ("BONUS2:1/FVSPLIT10TO2", 1 / 15), ("FVSPLTFRM100TO1", 0.01),
    ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share", 0.5),
    ("FV SPLT FRM RS 10/- TO RS", None),
])
def test_price_factor_more_wording(text, factor):
    got = ns.price_factor(text)
    assert got is None if factor is None else got == pytest.approx(factor)


def test_demerger_uses_the_price_gap_and_revised_date_is_not_an_issue():
    _, log = ns.adjust(_series(660.0, 400.0), _acts("DEMERGER"))
    assert list(log["status"]) == ["estimated"]
    revised = pd.concat([_acts("BONUS 1:1"), _acts("BONUS 1:1").assign(ex_date=pd.Timestamp("2026-12-24"))])
    prices = pd.concat([_series(1000.0, 500.0),
                        _series(500.0, 500.0).assign(date=pd.to_datetime(["2026-12-24", "2026-12-28"]))])
    _, log = ns.adjust(prices, revised)
    assert list(log["status"]) == ["applied", "not_needed"]


def test_nse_website_export_fills_gaps(tmp_path):
    (tmp_path / "manual").mkdir()
    (tmp_path / "manual" / "ca.csv").write_text(
        '\ufeff"SYMBOL","COMPANY NAME","SERIES","PURPOSE","FACE VALUE","EX-DATE"\n'
        '"SHRIRAMFIN","Shriram, Ltd","EQ","Face Value Split - From Rs 10/- To Rs 2/-","10","10-Jan-2025"\n',
        encoding="utf-8")
    got = ns.manual_actions(tmp_path)
    assert got.values.tolist() == [["SHRIRAMFIN", pd.Timestamp("2025-01-10"),
                                    "Face Value Split - From Rs 10/- To Rs 2/-"]]


def test_deep_demerger_is_estimated():          # SINTEX, 25 May 2017: opened at 0.17 of the last close
    prices, log = ns.adjust(_series(104.10, 17.90), _acts("DEMERGER"))
    assert list(log["status"]) == ["estimated"]
    assert prices["adj_factor"].iat[0] == pytest.approx(17.90 / 104.10)
