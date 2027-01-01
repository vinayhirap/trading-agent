"""News page bugs found 31 Dec 2026."""
from datetime import datetime, timedelta, timezone

from src.news.news_intelligence import NewsIntelligence
from src.news.parallel_fetcher import ParallelFetcher, RawNewsItem
from src.news.sentiment import score
from src.news.symbol_linker import symbol_linker


def link(title):
    return symbol_linker.link_article(title, "", "x", 0.0, "NEUTRAL", 1.0, "c")


def test_symbols_match_whole_words_only():
    assert link("Profit warning sends software firm lower").linked_symbols == []
    assert link("Goldman sets out its method").linked_symbols == []
    assert "CRUDEOIL" in link("OPEC weighs deeper cuts").linked_symbols
    assert "TCS" in link("TCS wins order").linked_symbols


def test_sentiment_needs_no_extra_package():
    assert score("Sensex crashes as stocks plunge")[1] == "BEARISH"
    assert score("Shares surge on record high profit")[1] == "BULLISH"
    assert score("RBI meets today")[1] == "NEUTRAL"


def test_undated_entry_is_not_shown_as_new(monkeypatch):
    class Reply:
        content = b"<rss><channel><item><title>Old story</title></item></channel></rss>"
        def raise_for_status(self): pass

    fetcher = ParallelFetcher()
    monkeypatch.setattr(fetcher._session, "get", lambda url, timeout: Reply())
    item = fetcher._fetch_one_feed("a", "https://example.com/rss", "c")[0]
    assert item.published is None and item.age_minutes > 60


def test_weekend_still_shows_headlines_and_their_time(monkeypatch):
    when = datetime.now(timezone.utc) - timedelta(hours=10)

    class Fetcher:
        health = {"a": 1, "b": 0}
        def fetch_all(self):
            return [RawNewsItem("RBI holds repo rate", "a", "https://example.com", when, "", "c", 600.0)]

    monkeypatch.setattr(NewsIntelligence, "_shared", {})
    news = NewsIntelligence()
    news._fetcher = Fetcher()
    assert news.get_all_linked(max_age=120)[0].published_at == when.isoformat()
    summary = news.get_market_sentiment()
    assert summary["high_impact"][0]["impact"] and summary["sources"]["failed"] == ["b"]


def test_phrases_that_only_look_like_companies():
    for title in ("India's reliance on imports grows", "Reliance Power shares jump",
                  "Athlete wins gold medal", "State Bank of Pakistan holds rates"):
        assert link(title).linked_symbols == [], title
    assert link("Nifty Bank hits high").linked_symbols == ["BANKNIFTY"]
    assert "RELIANCE" in link("Reliance Industries profit up").linked_symbols


def test_no_dead_reuters_feed_is_left():
    from src.news import news_manager, parallel_fetcher
    feeds = [url for group in parallel_fetcher.FEEDS.values() for url in group.values()]
    feeds += [*news_manager.CRUDE_RSS_FEEDS.values(), *news_manager.INDIA_RSS_FEEDS.values()]
    assert not [url for url in feeds if "feeds.reuters.com" in url]


def test_headlines_seen_live_on_1_jan():
    from src.news.parallel_fetcher import is_filler, title_key
    for title in ["Indiana", "Artificial intelligence", "College football | Latest News & Updates",
                  "Silver Rate Today in Jharsuguda (31 Dec 2026)", "Gold Rate Today in Gurgaon (31 Dec 2026)"]:
        assert is_filler(title), title
    assert not is_filler("Fed rate hike fears drag gold towards worst annual loss since 2013")
    a = "Analysis-Wars, hacks and the AI race top investors' 2027 geopolitical risk watchlist"
    assert title_key(a) == title_key(a.removeprefix("Analysis-"))
    assert title_key("Dollar may wrong-foot bears again, investors say") == title_key(
        "Dollar may wrong-foot bears again, say investors")
    assert "SBIN" not in link("Traders expect three Fed rate hikes by June").linked_symbols
    assert "SBIN" in link("RBI signals rate hike").linked_symbols
    assert "MARUTI" not in link("Trump signs bill banning Chinese autos").linked_symbols
    assert link("India's reliance on imported oil grows").linked_symbols == []
    assert link("Nifty Bank hits high").linked_symbols == ["BANKNIFTY"]


def test_dead_publisher_feed_falls_back(monkeypatch):
    fetcher = ParallelFetcher()
    monkeypatch.setattr(fetcher, "_fetch_one_feed", lambda name, url, cat: ["x"] if "news.google" in url else [])
    assert fetcher._fetch_source("kitco", "https://www.kitco.com/rss/", "gold") == ["x"]


def test_headlines_seen_live_on_1_jan_afternoon():
    from src.news.parallel_fetcher import is_filler
    assert is_filler("Media Kit - CoinDesk")
    assert link("Bank Nifty rises 450 pts from day's low").linked_symbols == ["BANKNIFTY"]
    assert symbol_linker.link_article("Small-cap stock hits upper circuit", "crude oil and gold", "x", 0, "N", 1, "c").linked_symbols == []
    assert score("Crude oil price sharply up on escalating Middle East tensions")[1] == "BULLISH"
    assert score("Eicher Motors shares spurt 5%, hit new peak on best-ever monthly sales")[1] == "BULLISH"
    assert score("Why are Anthropic shares falling?")[1] == "BEARISH"


def test_google_headline_loses_a_doubled_publisher_name(monkeypatch):
    class Reply:
        content = (b'<rss><channel><item><title>Gold trades flat on MCX today again - CNBC TV18 - CNBC TV18</title>'
                   b'<source url="https://example.com">CNBC TV18</source></item></channel></rss>')
        def raise_for_status(self): pass

    fetcher = ParallelFetcher()
    monkeypatch.setattr(fetcher._session, "get", lambda url, timeout: Reply())
    item = fetcher._fetch_one_feed("g", "https://news.google.com/rss/search?q=x", "gold")[0]
    assert item.title == "Gold trades flat on MCX today again"


def test_headlines_seen_live_on_1_jan_2pm():
    from src.news.parallel_fetcher import MARKET_WORDS, _brand
    assert _brand("CNBC TV18") == _brand("cnbctv18.com")
    assert link("Newly listed small-cap pharma stock rebounds 18%").linked_symbols == []
    assert "SUNPHARMA" in link("Pharma stocks rally").linked_symbols
    assert not MARKET_WORDS.search("Planning commission approves Trump's DC golf course project")
    assert not NewsIntelligence.IMPACT.intersection(link("Bank holiday calendar: Check RBI's list").macro_events)


def test_outlet_name_is_dropped_whoever_syndicated_it():
    from src.news.parallel_fetcher import strip_outlet
    assert strip_outlet("Gold trades flat; check futures rates - CNBC TV18") == "Gold trades flat; check futures rates"
    assert strip_outlet("Jeena Sikho shares surge - What's behind it?").endswith("What's behind it?")
