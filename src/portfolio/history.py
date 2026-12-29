"""
Groww order history: holding period, return per year (XIRR) and tax, which the holdings reply cannot give.

Tax rules checked 29 Dec 2026 (secondary sources): listed shares held up to 12 months are taxed at 20%,
longer at 12.5% above Rs 1,25,000 of long-term gain in a financial year, plus 4% cess. Surcharge,
losses carried from earlier years and the 2018 grandfathering are not handled. An estimate, not advice.
"""
import base64
import csv
import io
import json
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.portfolio.files import write_json

# data/cache/ is ignored by git: an order history must never be committed
TRADES = Path(__file__).resolve().parents[2] / "data" / "cache" / "groww_trades.json"
STCG, LTCG, EXEMPT, CESS = 0.20, 0.125, 125_000, 1.04
MIN_XIRR_DAYS = 90            # a shorter period turns a small move into an absurd yearly figure
MAX_BYTES = 5_000_000
COLUMNS = {"symbol": ("symbol", "trading symbol"), "name": ("stock name", "scrip name", "name"),
           "side": ("type", "trade type", "side", "buy/sell"), "quantity": ("quantity", "qty"),
           "price": ("price", "average price"), "value": ("value", "amount"),
           "date": ("execution date and time", "execution date", "trade date", "date"),
           "status": ("order status", "status")}


def _rows(data: bytes, filename: str) -> list:
    if filename.lower().endswith(".xlsx"):
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ValueError("Excel support is missing. Run: pip install openpyxl (or upload a CSV).")
        try:
            book = load_workbook(io.BytesIO(data), data_only=True)
        except Exception:
            raise ValueError("That Excel file could not be opened.")
        return [list(r) for r in book.worksheets[0].iter_rows(values_only=True)]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return list(csv.reader(io.StringIO(text)))


def _number(value) -> float:
    try:
        return float(str(value).replace(",", "").replace("\u20b9", "").strip())
    except ValueError:
        return 0.0


def _date(value) -> str | None:
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    text = str(value or "").strip()
    # Indian exports put the day first; ISO dates must not be read that way
    parsed = pd.to_datetime(text, dayfirst=not re.match(r"\d{4}-", text), errors="coerce")
    return None if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def parse(data: bytes, filename: str, resolve=lambda name: name.upper()) -> list:
    """Executed buys and sells from the file. The header may sit below a few title lines."""
    if len(data) > MAX_BYTES:
        raise ValueError("The file is larger than 5 MB.")
    rows = _rows(data, filename)
    for start, row in enumerate(rows):
        cells = [str(c or "").strip().lower() for c in row]
        at = {key: next((cells.index(n) for n in names if n in cells), None) for key, names in COLUMNS.items()}
        if all(at[k] is not None for k in ("side", "quantity", "date")) \
                and (at["price"] is not None or at["value"] is not None) \
                and (at["symbol"] is not None or at["name"] is not None):
            break
    else:
        raise ValueError("No order columns found. Use Groww's stock order history file "
                         "(symbol, type, quantity, value or price, execution date).")
    trades, unread = [], 0
    for row in rows[start + 1:]:
        get = lambda key: row[at[key]] if at[key] is not None and at[key] < len(row) else None
        side = str(get("side") or "").strip().upper()
        status = str(get("status") or "").strip().lower()
        if not any(str(c or "").strip() for c in row) or (status and not re.match("execut|complet|success", status)):
            continue
        symbol = str(get("symbol") or "").strip().upper() or resolve(str(get("name") or "").strip())
        quantity = _number(get("quantity"))
        price = _number(get("price")) or (_number(get("value")) / quantity if quantity > 0 else 0)
        when = _date(get("date"))
        if side not in ("BUY", "SELL") or not symbol or quantity <= 0 or price <= 0 or not when:
            unread += 1
            continue
        trades.append({"symbol": symbol.removesuffix("-EQ"), "date": when, "side": side,
                       "quantity": quantity, "price": price})
    if unread:
        raise ValueError(f"{unread} rows could not be read, so nothing was imported: partial history "
                         "would give wrong tax figures.")
    if not trades:
        raise ValueError("The file has no executed orders.")
    return trades


def lots(trades: list) -> dict:
    """Per symbol: shares still held (oldest sold first) and finished sales."""
    days = {}
    for t in trades:
        day = days.setdefault(t["symbol"], {}).setdefault(t["date"], {"BUY": [0, 0], "SELL": [0, 0]})
        day[t["side"]][0] += t["quantity"]
        day[t["side"]][1] += t["quantity"] * t["price"]
    out = {}
    for symbol, by_date in days.items():
        held, sold, short = [], [], False
        for when in sorted(by_date):
            (bought, cost), (sell, got) = by_date[when]["BUY"], by_date[when]["SELL"]
            intraday = min(bought, sell)          # bought and sold the same day is not a capital gain
            if bought > intraday:
                held.append([when, bought - intraday, cost / bought])
            left = sell - intraday
            while left > 1e-9 and held:
                take = min(left, held[0][1])
                sold.append({"bought": held[0][0], "sold": when, "gain": take * (got / sell - held[0][2])})
                held[0][1] -= take
                left -= take
                if held[0][1] <= 1e-9:
                    held.pop(0)
            short = short or left > 1e-9          # sold more than the file ever bought
        out[symbol] = {"held": held, "sold": sold, "short": short}
    return out


def is_long(bought: str, sold: str) -> bool:
    return pd.Timestamp(sold) > pd.Timestamp(bought) + pd.DateOffset(years=1)


def tax(short_gain: float, long_gain: float) -> float:
    if short_gain < 0:                            # a short-term loss reduces long-term gain, not the reverse
        long_gain, short_gain = long_gain + short_gain, 0
    return (short_gain * STCG + max(0, long_gain - EXEMPT) * LTCG) * CESS


def xirr(flows: list) -> float | None:
    """Yearly rate that makes the dated cash flows add to zero. Found by halving the range."""
    first = min(d for d, _ in flows)
    if (max(d for d, _ in flows) - first).days < MIN_XIRR_DAYS:
        return None
    value = lambda rate: sum(a / (1 + rate) ** ((d - first).days / 365) for d, a in flows)
    low, high = -0.9999, 100.0
    if value(low) * value(high) > 0:
        return None
    for _ in range(200):
        mid = (low + high) / 2
        low, high = (mid, high) if value(low) * value(mid) > 0 else (low, mid)
    return round(mid * 100, 1)


def summarise(rows: list, trades: list, today: date | None = None) -> dict:
    today = today or date.today()
    book = lots(trades)
    year_start = str(date(today.year - (today.month < 4), 4, 1))
    done = [s for b in book.values() for s in b["sold"] if s["sold"] >= year_start]
    realised = [sum(s["gain"] for s in done if is_long(s["bought"], s["sold"]) == k) for k in (False, True)]
    shares, unmatched, flows, open_gain = {}, [], [], [0, 0]
    for r in rows:
        b = book.get(r["symbol"])
        quantity = sum(q for _, q, _ in b["held"]) if b else 0
        if not b or b["short"] or abs(quantity - r["quantity"]) > 1e-6 or r["price"] is None:
            unmatched.append(r["symbol"])
            continue
        mine, gain, long_qty = [], [0, 0], 0
        for when, qty, price in b["held"]:
            long = is_long(when, str(today))
            gain[long] += qty * (r["price"] - price)
            long_qty += qty if long else 0
            mine.append((date.fromisoformat(when), -qty * price))
        mine.append((today, r["quantity"] * r["price"]))
        flows += mine
        open_gain = [open_gain[0] + gain[0], open_gain[1] + gain[1]]
        next_long = next((when for when, _, _ in b["held"] if not is_long(when, str(today))), None)
        shares[r["symbol"]] = {
            "first_bought": b["held"][0][0], "long_quantity": round(long_qty, 4), "xirr": xirr(mine),
            "short_gain": round(gain[0], 2), "long_gain": round(gain[1], 2),
            "next_long_date": str((pd.Timestamp(next_long) + pd.DateOffset(years=1, days=1)).date())
            if next_long else None}
    before = tax(*realised)
    return {"shares": shares, "unmatched": unmatched, "xirr": xirr(flows) if flows else None,
            "short_gain": round(open_gain[0], 2), "long_gain": round(open_gain[1], 2),
            "realised_short": round(realised[0], 2), "realised_long": round(realised[1], 2),
            "tax_if_sold": round(tax(realised[0] + open_gain[0], realised[1] + open_gain[1]) - before, 2),
            "tax_on_realised": round(before, 2), "from": min(t["date"] for t in trades),
            "to": max(t["date"] for t in trades), "year_from": year_start}


def load() -> list:
    try:
        return json.loads(TRADES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def import_file(encoded: str, filename: str, resolve) -> int:
    """The newest file replaces the old one, so uploading twice cannot count trades twice."""
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise ValueError("The upload was damaged. Try again.")
    trades = parse(data, filename, resolve)
    write_json(TRADES, trades)
    return len(trades)


def clear() -> None:
    TRADES.unlink(missing_ok=True)
