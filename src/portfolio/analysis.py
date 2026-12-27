"""
Evidence and a verdict for each holding. The verdict comes from the fixed rules in
review.py plus two safety downgrades. It is not backtested and is not a price forecast,
so it gives a date to look again, never a date until which to hold.
"""
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from loguru import logger

from scripts._data import daily
from scripts.screener import RULES, score
from src.portfolio.review import MAX_WEIGHT, review

CACHE = Path(__file__).resolve().parents[2] / "data" / "portfolio_analysis.json"
CHECK_DAYS = 30
WORKERS = 4
NEWS_URL = "https://news.google.com/rss/search"
NOISE = re.compile(r"share price|stock price|market cap|dividend history|seasonal returns", re.I)
RED_FLAG = re.compile(r"insolvenc|\bCIRP\b|bankrupt|\bdefault|fraud|\bscam\b|\braid|winding up|"
                      r"auditor.{0,20}(resign|quit)|SEBI (bars|bans)", re.I)
LENDERS = ("Bank", "Credit Services", "Mortgage Finance")   # debt and margin rules do not fit them
VERDICT = {"EXIT REVIEW": "SELL REVIEW", "TRIM REVIEW": "REDUCE", "HOLD, DO NOT ADD": "HOLD, DON'T ADD",
           "ADD CANDIDATE": "CAN ADD", "HOLD": "HOLD", "NO DATA": "NOT ENOUGH DATA"}
GROUPS = {"Adani": ("ADANIENT", "ADANIPOWER", "ADANIPORTS", "ADANIGREEN", "ADANIENSOL", "ATGL",
                    "AMBUJACEM", "ACC", "NDTV"),
          "Tata": ("TCS", "TATASTEEL", "TATAMOTORS", "TATAPOWER", "TATACONSUM", "TITAN", "TRENT",
                   "TATAELXSI", "TATACHEM", "TATACOMM")}


def yahoo_facts(symbol: str) -> dict:
    """Fundamentals, latest quarter, next results date and headlines. Any part may be missing."""
    import yfinance as yf
    facts = {"info": {}, "quarter": None, "next_results": None, "news": []}
    ticker = yf.Ticker(f"{symbol}.NS")
    def attempt(name, read, *args):
        try:
            return read(*args)
        except Exception as e:
            logger.warning(f"{symbol} {name}: {type(e).__name__}")
            return None

    facts["info"] = attempt("fundamentals", _info, ticker) or {}
    facts["quarter"] = attempt("results", _quarter, ticker) or _quarter_from_info(facts["info"])
    facts["next_results"] = attempt("results date", _next_results, ticker)
    company = facts["info"].get("longName") or symbol
    found = attempt("news", _google_news, company) or attempt("news", _news, ticker) or []
    facts["news"] = relevant(found, symbol, company)
    return facts


def _info(ticker) -> dict:
    return dict(ticker.info or {})


def _quarter(ticker) -> dict | None:
    table = ticker.quarterly_income_stmt
    latest = table.columns[0]
    before = [c for c in table.columns if 350 <= (latest - c).days <= 380]
    if not before:
        return None
    out = {"ended": str(latest.date())}
    for key, row in (("sales_yoy", "Total Revenue"), ("profit_yoy", "Net Income")):
        new, old = float(table.at[row, latest]), float(table.at[row, before[0]])
        if old > 0 and new == new:
            out[key] = round((new / old - 1) * 100, 1)
    return out if len(out) > 1 else None


def _quarter_from_info(info: dict) -> dict | None:
    """Yahoo's summary gives latest-quarter growth even when the statement table does not."""
    profit, sales, ended = (info.get(k) for k in ("earningsQuarterlyGrowth", "revenueGrowth", "mostRecentQuarter"))
    if profit is None or not ended:
        return None
    out = {"ended": str(datetime.fromtimestamp(ended, timezone.utc).date()),
           "profit_yoy": round(profit * 100, 1)}
    if sales is not None:
        out["sales_yoy"] = round(sales * 100, 1)
    return out


def parse_news(xml: bytes) -> list:
    items = []
    for item in ET.fromstring(xml).iter("item"):
        title, link, when = (item.findtext(k) or "" for k in ("title", "link", "pubDate"))
        if title:
            stamp = parsedate_to_datetime(when) if when else None
            items.append({"title": title, "url": link, "date": str(stamp.date()) if stamp else ""})
    return sorted(items, key=lambda n: n["date"], reverse=True)


def _core(text: str) -> str:
    text = text.lower().replace("&", " and ").replace("-", " ").replace("asset management company", "amc")
    text = text.replace("asset management", "amc")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split()).removesuffix(" limited").removesuffix(" ltd")


def relevant(items: list, symbol: str, company: str) -> list:
    """Headlines that name this company; share-quote pages are dropped. Not perfect."""
    words = _core(company).split()
    size = 3 if words[:1] and words[0] in ("indian", "housing", "icici", "national", "bharat") else 2
    names = {" ".join(words[:size])} if words else set()
    if not words or symbol.lower() != words[0]:
        names.add(symbol.lower())
    kept = []
    for item in items:
        title = f" {_core(item['title'])} "
        if any(f" {n} " in title for n in names) and not NOISE.search(item["title"]):
            kept.append(item)
    return kept[:6]


def red_flags(news: list) -> list:
    """Headlines with words that deserve reading before anything else."""
    return [n["title"] for n in news if RED_FLAG.search(n["title"])]


def _google_news(company: str) -> list:
    name = company
    for suffix in (" Limited", " Ltd.", " Ltd"):
        name = name.removesuffix(suffix)
    reply = requests.get(NEWS_URL, timeout=10, params={
        "q": f'"{name}" when:30d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    reply.raise_for_status()
    return parse_news(reply.content)


def _next_results(ticker) -> str | None:
    upcoming = [d for d in ticker.calendar.get("Earnings Date", []) if d >= date.today()]
    return str(min(upcoming)) if upcoming else None


def _news(ticker) -> list:
    items = []
    for raw in (ticker.news or [])[:6]:
        item = raw.get("content", raw)
        link = (item.get("canonicalUrl") or {}).get("url") or item.get("link") or ""
        if item.get("title"):
            items.append({"title": item["title"], "url": link, "date": str(item.get("pubDate") or "")[:10]})
    return items


def technicals(close, volume, market) -> dict:
    market = market.reindex(close.index).ffill()
    price = float(close.iloc[-1])
    ago = lambda s, n: float(s.iloc[-1] / s.iloc[-n - 1] - 1) * 100 if len(s) > n else None
    out = {"price": round(price, 2), "as_of": str(close.index[-1].date()),
           "off_high": round((price / float(close.tail(252).max()) - 1) * 100, 1),
           "spark": [round(float(v), 2) for v in close.tail(250).iloc[::3]] + [round(price, 2)]}
    for name, days in (("m1", 21), ("m3", 63), ("m6", 126), ("m12", 252)):
        own, index = ago(close, days), ago(market, days)
        out[name] = None if own is None else round(own, 1)
        out[f"{name}_vs_nifty"] = None if own is None or index is None else round(own - index, 1)
    for days in (50, 200):
        out[f"sma{days}"] = round(float(close.tail(days).mean()), 2) if len(close) >= days else None
    change = close.diff()
    up, down = change.clip(lower=0).tail(14).mean(), -change.clip(upper=0).tail(14).mean()
    out["rsi"] = round(float(100 - 100 / (1 + up / down))) if down else 100
    base = float(volume.tail(90).mean())
    out["volume_ratio"] = round(float(volume.tail(20).mean()) / base, 2) if base else None
    recent = volume.tail(20)
    out["up_volume_pct"] = round(float(recent[change.tail(20) > 0].sum() / recent.sum()) * 100) if recent.sum() else None
    out["volatility"] = round(float(close.pct_change().tail(63).std() * 252 ** 0.5) * 100)
    return out


def pillars(tech: dict, facts: dict, points: int | None, lender: bool = False) -> list:
    out = []
    add = lambda name, state, text: out.append({"name": name, "state": state, "text": text})
    price, s50, s200 = tech["price"], tech["sma50"], tech["sma200"]
    if s200:
        state = "good" if price > s50 > s200 else "bad" if price < s200 else "neutral"
        add("Trend", state, f"Price ₹{price:,.2f}, 50-day ₹{s50:,.2f}, 200-day ₹{s200:,.2f}")
    else:
        add("Trend", "unknown", "Less than 200 days of history")
    if tech["m6_vs_nifty"] is not None:
        gap = tech["m6_vs_nifty"]
        add("Momentum", "good" if gap > 5 else "bad" if gap < -5 else "neutral",
            f"6 months {tech['m6']:+}% ({gap:+} points vs NIFTY), RSI {tech['rsi']}")
    else:
        add("Momentum", "unknown", "Less than 6 months of history")
    ratio, ups = tech["volume_ratio"], tech["up_volume_pct"]
    if ratio is not None and ups is not None:
        add("Volume", "good" if ups >= 60 else "bad" if ups <= 40 else "neutral",
            f"20-day volume is {ratio}x the 90-day average; {ups}% of it on up days")
    quarter = facts["quarter"]
    if quarter and "profit_yoy" in quarter:
        profit = quarter["profit_yoy"]
        sales = f", sales {quarter['sales_yoy']:+}%" if "sales_yoy" in quarter else ""
        add("Latest results", "good" if profit > 10 else "bad" if profit < 0 else "neutral",
            f"Quarter to {quarter['ended']}: profit {profit:+}%{sales} on a year earlier")
    else:
        add("Latest results", "unknown", "Not available; check the company filing")
    if lender:
        add("Fundamentals", "unknown", "Not scored for banks and lenders; check bad loans, capital and return on assets")
    elif points is None:
        add("Fundamentals", "unknown", "Too little data")
    else:
        add("Fundamentals", "good" if points >= 7 else "bad" if points <= 4 else "neutral",
            f"Score {points}/11 (growth, return on equity, margin, debt, valuation)")
    return out


def analyse(holding: dict, df, market, facts: dict, weight: float, group_weight: float,
            today: date | None = None) -> dict:
    today = today or date.today()
    info = facts["info"]
    known = sum(info.get(k) is not None for k in RULES if k in info)
    tech = technicals(df["close"], df["volume"], market) if len(df) > 20 else None
    if tech:
        info = {**info, "above_200dma": bool(tech["price"] > tech["sma200"]) if tech["sma200"] else None,
                "return_12m": None if tech["m12"] is None else tech["m12"] / 100}
        known = score(info)[1]
    points = score(info)[0] if known >= len(RULES) - 2 else None
    lender = any(word in str(info.get("industry") or "") for word in LENDERS)
    if lender:
        points = None
    close = df["close"] if len(df) else market.iloc[:0]
    base = review(holding["symbol"], close, market, holding["avg_buy_price"], weight, points)
    verdict, why = VERDICT[base["action"]], [base["why"]]
    if lender:
        why = [base["why"].replace("fundamentals not available", "fundamentals not scored for lenders")]
    profit = (facts["quarter"] or {}).get("profit_yoy")
    if verdict == "CAN ADD" and profit is not None and profit < 0:
        verdict, why = "HOLD", why + ["latest quarterly profit fell, so no adding"]
    if verdict == "CAN ADD" and group_weight > MAX_WEIGHT:
        verdict, why = "HOLD", why + ["this business group is already a large share of the portfolio"]

    watch = []
    if tech and tech["sma200"]:
        level = f"₹{tech['sma200']:,.2f} (200-day average)"
        watch.append(f"Turns weaker if it closes below {level}" if tech["price"] > tech["sma200"]
                     else f"Improves if it closes back above {level}")
    if weight > MAX_WEIGHT:
        watch.append(f"Concentration flag clears below {MAX_WEIGHT:.0%} of the portfolio")
    upcoming = facts["next_results"]
    check = today + timedelta(days=CHECK_DAYS)
    if upcoming:
        check = min(check, date.fromisoformat(upcoming) + timedelta(days=1))
        watch.append(f"Read the results due {upcoming}")
    price = tech["price"] if tech else holding["avg_buy_price"]
    return {"symbol": holding["symbol"], "verdict": verdict, "why": why,
            "quantity": holding["quantity"], "avg": holding["avg_buy_price"], "price": price,
            "value": round(price * holding["quantity"], 2),
            "pnl": round((price - holding["avg_buy_price"]) * holding["quantity"], 2),
            "pnl_pct": round((price / holding["avg_buy_price"] - 1) * 100, 1),
            "weight": round(weight * 100, 1), "tech": tech,
            "pillars": pillars(tech, facts, points, lender) if tech else [],
            "watch": watch, "check_on": str(check), "next_results": upcoming, "news": facts["news"],
            "flags": red_flags(facts["news"])}


def build(holdings: list, fetch_daily=daily, fetch_facts=yahoo_facts) -> dict:
    market = fetch_daily("NIFTY50", 800)
    if market.empty:
        raise RuntimeError("Could not download NIFTY 50 prices. Try again in a few minutes.")
    # downloads are mostly waiting, so run a few at once (more invites Yahoo to refuse)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        data = list(pool.map(lambda h: (h, fetch_daily(h["symbol"], 800), fetch_facts(h["symbol"])), holdings))
    values = {h["symbol"]: h["quantity"] * (float(df["close"].iloc[-1]) if len(df) else h["avg_buy_price"])
              for h, df, _ in data}
    total = sum(values.values())
    groups = {g: sum(values.get(s, 0) for s in members) / total for g, members in GROUPS.items()}
    rows = []
    for h, df, facts in data:
        group = max((groups[g] for g, m in GROUPS.items() if h["symbol"] in m), default=0)
        rows.append(analyse(h, df, market["close"], facts, values[h["symbol"]] / total, group))
    order = ["REDUCE", "SELL REVIEW", "HOLD, DON'T ADD", "HOLD", "CAN ADD", "NOT ENOUGH DATA"]
    rows.sort(key=lambda r: (order.index(r["verdict"]), -r["weight"]))
    warnings = [f"{r['symbol']} is {r['weight']}% of your holdings" for r in rows if r["weight"] > MAX_WEIGHT * 100]
    warnings += [f"{g} group companies are {w:.0%} of your holdings" for g, w in groups.items() if w > MAX_WEIGHT]
    warnings += [f"{r['symbol']}: a headline mentions a serious problem. Read it: {r['flags'][0]}"
                 for r in rows if r["flags"]]
    return {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "prices_to": str(market.index[-1].date()), "total": round(total, 2),
            "pnl": round(sum(r["pnl"] for r in rows), 2), "warnings": warnings, "rows": rows}


def load() -> dict | None:
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save(report: dict) -> None:
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(report), encoding="utf-8")
