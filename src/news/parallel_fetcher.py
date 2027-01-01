# trading-agent/src/news/parallel_fetcher.py
"""
Parallel News Fetcher — async concurrent RSS + GNews fetching.

Why parallel matters:
  Current NewsManager fetches feeds sequentially. With 6 RSS feeds,
  each taking 1-3s, that's 6-18s per refresh. During that time
  Streamlit blocks. Parallel fetching gets all 6 feeds in ~2-3s total.

Architecture:
  - asyncio + aiohttp for concurrent HTTP requests
  - ThreadPoolExecutor fallback for environments where asyncio is tricky
  - Each symbol/sector gets its own feed list
  - Results merged, deduplicated, scored, cached

Feed coverage:
  - Indices:    Economic Times, Moneycontrol, Business Standard
  - Equity:     Company-specific GNews queries
  - Commodity:  OilPrice, Reuters Energy, WGC (gold), EIA
  - Crypto:     CoinDesk RSS, CryptoPanic
  - Forex:      Investing.com RSS, FXStreet
  - Global:     Reuters World, AP Business
"""
import calendar
import html
import re
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Optional
from loguru import logger

import feedparser
import requests

# ── Feed registry per asset category ─────────────────────────────────────────

def _google(query: str) -> str:
    """Google News RSS: Reuters ended its feeds in 2020 and AP in 2024."""
    return f"https://news.google.com/rss/search?q={requests.utils.quote(query)}+when:1d&hl=en-IN&gl=IN&ceid=IN:en"


FEEDS = {
    "india_market": {
        "economic_times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "moneycontrol":   "https://www.moneycontrol.com/rss/marketoutlook.xml",
        "business_std":   "https://www.business-standard.com/rss/markets-106.rss",
        "livemint":       "https://www.livemint.com/rss/markets",
        "google_india":   _google("Nifty OR Sensex OR RBI OR SEBI"),
    },
    "crude_oil": {
        "oilprice":       "https://oilprice.com/rss/main",
        "reuters_energy": _google("site:reuters.com/business/energy"),
    },
    "gold": {
        "kitco":          "https://www.kitco.com/rss/",
        "google_gold":    _google("MCX gold OR comex gold OR bullion"),
    },
    "crypto": {
        "coindesk":       "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "cointelegraph":  "https://cointelegraph.com/rss",
    },
    "global": {
        "reuters_world":  _google("site:reuters.com markets"),
        "ap_business":    _google("site:apnews.com (stocks OR economy OR inflation OR oil)"),
    },
    "forex": {
        "investing_fx":   "https://www.investing.com/rss/news_14.rss",
    },
}

# GNews query templates per symbol type (uses free GNews API or gnewsclient)
GNEWS_QUERIES = {
    "NIFTY50":   "Nifty 50 stock market India",
    "BANKNIFTY": "Bank Nifty India banking",
    "RELIANCE":  "Reliance Industries stock",
    "TCS":       "TCS Tata Consultancy stock",
    "HDFCBANK":  "HDFC Bank stock India",
    "GOLD":      "Gold price MCX India",
    "CRUDEOIL":  "crude oil price MCX India",
    "BTC":       "Bitcoin price crypto",
    "ETH":       "Ethereum price crypto",
}

# used under the same name when a publisher's own feed returns nothing
FALLBACKS = {
    "coindesk":     _google("site:coindesk.com"),
    "kitco":        _google("site:kitco.com gold OR silver"),
    "moneycontrol": _google("site:moneycontrol.com markets"),
}

# section pages and daily city-wise price listings are not news
FILLER = re.compile(r"latest news|^(media kit|about us|contact us|advertise)\b|(gold|silver)\b.*\b(rates?|prices?) today|city[- ]wise", re.I)


def _brand(name: str) -> str:
    """"CNBC TV18" and "cnbctv18.com" are the same publisher."""
    return re.sub(r"\.(com|co|in|net|org)\b|[^a-z0-9]", "", name.lower())


# AP's search returns general stories too
MARKET_WORDS = re.compile(r"\b(stocks?|shares?|markets?|econom\w+|inflation|rates?|oil|gold|trade|tariffs?|"
                          r"banks?|fed|jobs|dollar|invest\w+|earnings|prices?|crypto|bitcoin)\b", re.I)


# syndicated copies keep the first outlet's name even when Google lists another one
OUTLETS = {_brand(n) for n in ("CNBC TV18", "Moneycontrol", "Mint", "Livemint", "The Economic Times",
                               "Business Standard", "Business Today", "NDTV Profit", "Zee Business",
                               "The Hindu BusinessLine", "Financial Express", "Reuters", "AP News")}


def strip_outlet(title: str) -> str:
    head, dash, tail = title.rpartition(" - ")
    return head if dash and _brand(tail) in OUTLETS else title


def is_filler(title: str) -> bool:
    return len(title.split()) < 4 or FILLER.search(title) is not None


def title_key(title: str) -> str:
    """The same story reworded in order, or tagged "Analysis-", counts once."""
    bare = re.sub(r"^(analysis|exclusive|explainer|factbox)\s*[-:]\s*", "", title.lower())
    return " ".join(sorted(re.findall(r"[a-z0-9]+", bare)))


FETCH_TIMEOUT = 8    # seconds per feed
MAX_WORKERS   = 10   # parallel threads
UNDATED_AGE   = 23 * 60   # minutes


@dataclass
class RawNewsItem:
    title:      str
    source:     str
    url:        str
    published:  Optional[datetime]
    summary:    str
    feed_cat:   str       # which feed category this came from
    age_minutes: float


class ParallelFetcher:
    """
    Fetches multiple RSS feeds concurrently using ThreadPoolExecutor.
    Falls back gracefully if any feed fails.

    Usage:
        fetcher = ParallelFetcher()
        items = fetcher.fetch_all(categories=["india_market", "crude_oil"])
        items = fetcher.fetch_for_symbol("BTC")  # uses GNews
    """

    def __init__(self, max_workers: int = MAX_WORKERS, timeout: int = FETCH_TIMEOUT):
        self._max_workers = max_workers
        self._timeout     = timeout
        self._session     = requests.Session()
        self._session.headers.update({"User-Agent": "Mozilla/5.0 TradingAgent/2.0"})
        self._cache: dict = {}
        self._cache_ttl   = 120   # 2 minutes
        self.health: dict[str, int] = {}     # headlines per source at the last fetch

    def fetch_all(self, categories: list[str] = None) -> list[RawNewsItem]:
        """
        Fetch all feeds in the given categories concurrently.
        Returns deduplicated list of RawNewsItem sorted by recency.
        """
        cats = categories or list(FEEDS.keys())
        feed_tasks = []
        for cat in cats:
            for source_name, url in FEEDS.get(cat, {}).items():
                feed_tasks.append((source_name, url, cat))

        if not feed_tasks:
            return []

        # Check cache first
        cache_key = "|".join(sorted(cats))
        cached = self._get_cache(cache_key)
        if cached is not None:
            return cached

        logger.info(f"ParallelFetcher: fetching {len(feed_tasks)} feeds concurrently...")
        t0 = time.time()

        all_items: list[RawNewsItem] = []

        # every request has its own timeout, so no future can hang
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(self._fetch_source, source, url, cat): source
                for source, url, cat in feed_tasks
            }
            for future in as_completed(futures):
                source = futures[future]
                try:
                    items = future.result()
                except Exception as e:
                    logger.debug(f"Feed {source} failed: {type(e).__name__}")
                    items = []
                self.health[source] = len(items)
                all_items.extend(items)

        # Deduplicate by title hash
        seen    = set()
        deduped = []
        for item in all_items:
            h = title_key(item.title)
            off_topic = item.source == "ap_business" and not MARKET_WORDS.search(item.title)
            if h not in seen and not off_topic and not is_filler(item.title):
                seen.add(h)
                deduped.append(item)

        # Sort by recency
        deduped.sort(key=lambda x: x.age_minutes)

        elapsed = time.time() - t0
        logger.info(
            f"ParallelFetcher: {len(deduped)} unique items from {len(feed_tasks)} feeds "
            f"in {elapsed:.1f}s"
        )

        if deduped:                       # an outage is retried, not remembered
            self._set_cache(cache_key, deduped)
        return deduped

    def fetch_for_symbol(self, symbol: str, max_results: int = 10) -> list[RawNewsItem]:
        """
        Fetch symbol-specific news using GNews free API.
        Falls back to keyword search in existing feeds.
        """
        cache_key = f"sym_{symbol}"
        cached = self._get_cache(cache_key)
        if cached is not None:
            return cached

        items = []

        # Try GNews free tier
        query = GNEWS_QUERIES.get(symbol, f"{symbol} stock India")
        gnews_items = self._fetch_gnews(query, symbol, max_results)
        items.extend(gnews_items)

        # Supplement with keyword filter from all feeds if GNews gives nothing
        if len(items) < 3:
            all_items = self.fetch_all()
            kw        = symbol.lower()
            items.extend([
                i for i in all_items
                if kw in i.title.lower() or kw in i.summary.lower()
            ][:max_results])

        # Deduplicate
        seen, result = set(), []
        for item in items:
            h = hashlib.md5(item.title[:60].lower().encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                result.append(item)

        result = result[:max_results]
        self._set_cache(cache_key, result)
        return result

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fetch_source(self, source_name: str, url: str, feed_cat: str) -> list[RawNewsItem]:
        items = self._fetch_one_feed(source_name, url, feed_cat)
        if not items and source_name in FALLBACKS:
            items = self._fetch_one_feed(source_name, FALLBACKS[source_name], feed_cat)
        return items

    def _fetch_one_feed(
        self, source_name: str, url: str, feed_cat: str
    ) -> list[RawNewsItem]:
        """Fetch a single RSS feed. Called from thread pool."""
        items = []
        try:
            # feedparser's own downloader has no timeout
            resp = self._session.get(url, timeout=self._timeout)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)

            for entry in feed.entries[:20]:
                try:
                    title = re.sub(r"<[^>]+>", "", html.unescape(entry.get("title", ""))).strip()
                    if "news.google.com" in url:          # "Headline - Publisher"
                        publisher = (entry.get("source") or {}).get("title", "")
                        title = title.rsplit(" - ", 1)[0]
                        head, dash, tail = title.rpartition(" - ")
                        if dash and publisher and _brand(tail) == _brand(publisher):
                            title = head      # some headlines already end with the publisher's name
                    title = strip_outlet(title)
                    if not title:
                        continue
                    summary = "" if "news.google.com" in url else entry.get("summary", "")
                    summary = html.unescape(re.sub(r"<[^>]+>", " ", summary)).strip()[:500]
                    link    = entry.get("link", "")
                    parsed  = entry.get("published_parsed") or entry.get("updated_parsed")
                    published = datetime.fromtimestamp(calendar.timegm(parsed), timezone.utc) if parsed else None
                    # undated headlines must not pose as new ones
                    age_mins = ((datetime.now(timezone.utc) - published).total_seconds() / 60
                                if published else UNDATED_AGE)

                    items.append(RawNewsItem(
                        title       = title,
                        source      = source_name,
                        url         = link,
                        published   = published,
                        summary     = summary,
                        feed_cat    = feed_cat,
                        age_minutes = age_mins,
                    ))
                except Exception:
                    continue

        except Exception as e:
            logger.debug(f"_fetch_one_feed({source_name}): {e}")

        return items

    def _fetch_gnews(
        self, query: str, symbol: str, max_results: int
    ) -> list[RawNewsItem]:
        """Fetch from GNews free API (100 req/day on free tier)."""
        items = []
        try:
            # GNews free API endpoint
            api_key = self._get_gnews_key()
            if not api_key:
                return []

            url = (
                f"https://gnews.io/api/v4/search"
                f"?q={requests.utils.quote(query)}"
                f"&lang=en&country=in&max={max_results}"
                f"&token={api_key}"
            )
            resp = self._session.get(url, timeout=self._timeout)
            if resp.status_code != 200:
                return []

            data = resp.json()
            for art in data.get("articles", []):
                published = self._parse_date(art.get("publishedAt", ""))
                age_mins  = (
                    datetime.now(timezone.utc) - published
                ).total_seconds() / 60
                items.append(RawNewsItem(
                    title       = art.get("title", "").strip(),
                    source      = "gnews",
                    url         = art.get("url", ""),
                    published   = published,
                    summary     = art.get("description", "")[:500],
                    feed_cat    = "gnews",
                    age_minutes = age_mins,
                ))
        except Exception as e:
            logger.debug(f"GNews fetch failed: {e}")
        return items

    def _get_gnews_key(self) -> Optional[str]:
        try:
            from config.settings import settings
            return getattr(settings, "GNEWS_API_KEY", None) or None
        except Exception:
            return None

    def _parse_date(self, date_str: str) -> datetime:
        if not date_str:
            return datetime.now(timezone.utc)
        import email.utils
        try:
            return email.utils.parsedate_to_datetime(date_str).astimezone(timezone.utc)
        except Exception:
            pass
        for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z",
                    "%Y-%m-%dT%H:%M:%S.%fZ"):
            try:
                dt = datetime.strptime(date_str, fmt)
                return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return datetime.now(timezone.utc)

    def _get_cache(self, key: str):
        entry = self._cache.get(key)
        if entry and (time.time() - entry[0]) < self._cache_ttl:
            return entry[1]
        return None

    def _set_cache(self, key: str, data):
        self._cache[key] = (time.time(), data)


# Module-level singleton
parallel_fetcher = ParallelFetcher()