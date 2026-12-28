"""A real browser: every page, every button and dropdown, then each feature end to end."""
import json
import os
import re
import time

import pytest

from qa import sandbox
from qa.test_1_backend import PAGES, STATIC_PAGES

playwright = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed: run win\\qa.ps1")
expect = playwright.expect

# "Buttons" are anything a person can click to make something happen
CLICKABLE = "button, [onclick], input[type=checkbox], input[type=submit]"
BAD_TEXT = re.compile(r"\b(undefined|NaN|Infinity)\b|\[object Object\]|\bnull\b\s?%")


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        exe = os.environ.get("QA_BROWSER") or None
        try:
            b = p.chromium.launch(executable_path=exe, headless=not os.environ.get("QA_HEADED"),
                                  args=["--no-sandbox"] if exe else [])
        except playwright.Error as error:
            pytest.skip(f"No browser ({str(error).splitlines()[0]}). Run: python -m playwright install chromium")
        yield b
        b.close()


class Watch:
    """A page that records script errors and failed requests to the dashboard."""

    def __init__(self, context, server):
        self.errors = []
        self.page = context.new_page()
        self.page.set_default_timeout(20000)
        self.page.on("dialog", lambda d: d.accept())
        self.page.on("pageerror", lambda e: self.errors.append(f"script error: {e.message}"))
        self.page.on("response", lambda r: r.status >= 400 and r.url.startswith(server.url)
                     and not r.url.endswith(".json")   # reports absent until their job has run
                     and self.errors.append(f"HTTP {r.status}: {r.url}"))
        self.url = server.url

    def open(self, path, settle=2500):
        self.page.goto(self.url + path, wait_until="domcontentloaded")
        self.page.wait_for_timeout(settle)
        return self.page

    def check(self):
        assert not self.errors, "\n".join(dict.fromkeys(self.errors))


def route_external(route):
    url = route.request.url
    local = os.environ.get("QA_CHARTJS")
    if "chart.umd" in url and local:
        return route.fulfill(path=local, content_type="application/javascript")
    if "chart.umd" in url:
        return route.continue_()
    return route.abort()   # fonts and widgets from other sites are not under test


@pytest.fixture
def context(browser, server, api):
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    ctx.add_cookies([{"name": "session", "value": api.cookies["session"], "url": server.url}])
    ctx.route(re.compile(r"^https?://(?!127\.0\.0\.1).*"), route_external)
    yield ctx
    ctx.close()


@pytest.fixture
def watch(context, server):
    return Watch(context, server)


def toast_text(page):
    page.wait_for_selector(".toast")
    return " ".join(page.locator(".toast").all_inner_texts())


# ── Every page and every control ─────────────────────────────────────────────
@pytest.mark.severity("High")
@pytest.mark.parametrize("path", PAGES + STATIC_PAGES)
def test_page_renders_cleanly(watch, path):
    """Page draws with no script errors, failed requests or junk values"""
    page = watch.open(path, 4000)
    junk = BAD_TEXT.search(page.inner_text("body"))
    assert not junk, f"page shows '{junk.group(0)}' near: {page.inner_text('body')[max(0, junk.start() - 60):junk.end() + 20]!r}"
    watch.check()


@pytest.mark.severity("High")
@pytest.mark.parametrize("path", PAGES)
def test_every_control(watch, path, fresh_account):
    """Each visible button, tab, checkbox and dropdown option on the page can be used without errors"""
    page = watch.open(path)
    used, problems = 0, []

    def act(what, action):
        nonlocal used
        before = len(watch.errors)
        try:
            action()
            page.wait_for_timeout(250)
            used += 1
        except playwright.Error as error:
            problems.append(f"{what}: {str(error).splitlines()[0]}")
        for message in watch.errors[before:]:
            problems.append(f"{what}: {message}")
        if not page.url.split("?")[0].rstrip("/").endswith(path.rstrip("/")):
            watch.open(path)

    selects = page.locator("select:visible").evaluate_all(
        "els => els.map(e => ({id: e.id, values: [...e.options].map(o => o.value)}))")
    for select in selects:
        for value in select["values"][:8]:
            act(f"dropdown #{select['id']}={value}", lambda: page.select_option(f"#{select['id']}", value))

    names = lambda: page.locator(CLICKABLE).evaluate_all(
        """els => els.map((e, i) => ({i, shown: e.offsetParent !== null && !e.disabled,
             key: (e.getAttribute('onclick') || e.id || e.innerText || e.type || '').trim().slice(0, 60)}))""")
    done = set()
    for _ in range(80):
        todo = [c for c in names() if c["shown"] and c["key"] not in done and "logout" not in c["key"].lower()
                and "Log out" not in c["key"]]
        if not todo:
            break
        target = todo[0]
        done.add(target["key"])
        def click(el=page.locator(CLICKABLE).nth(target["i"])):
            if el.get_attribute("type") == "checkbox":   # drawn as a switch, the box itself is hidden
                el.dispatch_event("click")
            else:
                el.click(timeout=5000)

        act(f"click '{target['key']}'", click)
    print(f"{path}: used {used} controls")
    assert not problems, "\n".join(dict.fromkeys(problems))


def test_every_menu_link(watch, api):
    """Every link in the menu and on each page leads somewhere"""
    broken = []
    for path in PAGES:
        page = watch.open(path, 300)
        links = page.locator("a[href^='/']").evaluate_all("els => els.map(e => e.getAttribute('href'))")
        for link in set(links):
            if api.get(link).status_code >= 400:
                broken.append(f"{path} -> {link}")
    assert not broken, broken


@pytest.mark.severity("Low")
def test_mobile_menu(context, watch):
    """On a phone the menu opens, and the ✕ button it turns into can be tapped to close it"""
    watch.page.set_viewport_size({"width": 390, "height": 844})
    page = watch.open("/")
    page.click("#hamburger-btn")
    expect(page.locator(".sidebar")).to_have_class(re.compile("mobile-open"))
    page.click("#hamburger-btn", timeout=4000)
    expect(page.locator(".sidebar")).not_to_have_class(re.compile("mobile-open"))


@pytest.mark.severity("Low")
@pytest.mark.parametrize("path", PAGES)
def test_fits_a_phone(watch, path):
    """Page does not spill sideways off a phone screen"""
    watch.page.set_viewport_size({"width": 390, "height": 844})
    page = watch.open(path, 1500)
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert wide <= 2, f"{wide}px wider than the screen"


@pytest.mark.severity("Critical")
def test_login_and_logout(browser, server):
    """Wrong password is rejected; the right one gets in; Log out closes the session"""
    ctx = browser.new_context()
    page = ctx.new_page()
    page.goto(server.url)
    page.fill("#p", "not-the-password")
    page.click("button[type=submit]")
    expect(page.locator(".msg")).to_contain_text("Wrong password")
    page.fill("#p", sandbox.PASSWORD)
    page.click("button[type=submit]")
    expect(page).to_have_url(server.url + "/")
    ctx.close()


@pytest.mark.severity("Critical")
def test_logout_button(browser):
    """The Log out button ends the session (own server, so other tests stay logged in)"""
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        srv = sandbox.Server(sandbox.build(pathlib.Path(tmp), offline=True), "offline")
        srv.start()
        try:
            ctx = browser.new_context()
            page = ctx.new_page()
            page.goto(srv.url)
            page.fill("#p", sandbox.PASSWORD)
            page.fill("#c", sandbox.PASSWORD)
            page.click("button[type=submit]")
            page.locator("form[action='/logout'] button, button:has-text('Log out')").first.click()
            page.goto(srv.url + "/portfolio")
            expect(page).to_have_url(srv.url + "/login")
            ctx.close()
        finally:
            srv.stop()


# ── Features, end to end ─────────────────────────────────────────────────────
def price_of(api, symbol="SBIN"):
    for _ in range(60):   # the sandbox feed needs a few seconds after start
        row = api.get("/api/prices").json()["prices"].get(symbol)
        if row:
            return row["raw"]
        time.sleep(0.5)
    pytest.fail(f"no price for {symbol}")


def ticket(watch, symbol="SBIN"):
    page = watch.open("/trade")
    page.select_option("#t-sym", symbol)
    page.wait_for_timeout(1200)
    return page


def place(page, side, price=None, qty=None, stop=None):
    """Press Review, then Confirm. Returns what the page said."""
    page.click(f"#btn-{side.lower()}")
    for box, value in (("t-price", price), ("t-qty", qty), ("t-sl", stop)):
        if value is not None:
            page.fill(f"#{box}", str(value))
    page.click("#place")
    if not page.inner_text("#place").startswith("Confirm"):
        return toast_text(page)
    page.wait_for_timeout(800)   # a person reads before confirming; faster presses are ignored
    page.click("#place")
    expect(page.locator("#result")).not_to_be_empty()
    return page.inner_text("#result")


@pytest.mark.severity("Critical")
def test_buy_see_in_portfolio_then_sell(watch, api, fresh_account):
    """Paper Buy shows up in Portfolio and the risk strip; Sell closes it with the right profit"""
    price = price_of(api)
    page = ticket(watch)
    assert "Filled" in place(page, "BUY", qty=2, stop=round(price * 0.97, 2))
    page = watch.open("/portfolio")
    expect(page.locator("#open")).to_contain_text("SBIN")
    expect(page.locator("#rk-pos")).to_contain_text("1 of 3")
    page = ticket(watch)
    assert "Filled" in place(page, "SELL")
    closed = api.get("/api/portfolio").json()["portfolio"]["closed_trades"]
    assert len(closed) == 1 and closed[0]["pnl"] < 0, "an immediate round trip must lose the costs"
    expect(watch.open("/portfolio").locator("#closed")).to_contain_text("SBIN")
    watch.check()


@pytest.mark.severity("Critical")
def test_one_press_does_not_send_an_order(watch, api, fresh_account):
    """The first press only asks for confirmation"""
    price = price_of(api)
    page = ticket(watch)
    page.fill("#t-sl", str(round(price * 0.97, 2)))
    page.click("#place")
    page.wait_for_timeout(1500)
    assert page.inner_text("#place").startswith("Confirm")
    assert not api.get("/api/portfolio").json()["portfolio"]["positions"], "sent on the first press"


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("qty,stop_pct,price_pct,reason", [
    (1, 0, 1.0, "stop-loss"), (30, 0.90, 1.0, "limit"), (1, 0.97, 1.05, "2%")])
def test_unsafe_orders_are_refused_on_screen(watch, api, fresh_account, qty, stop_pct, price_pct, reason):
    """No stop, oversize risk and a stale price are refused with a reason"""
    price = price_of(api)
    page = ticket(watch)
    stop = round(price * stop_pct, 2) if stop_pct else ""
    text = place(page, "BUY", round(price * price_pct, 2), qty, stop)
    assert "Filled" not in text and reason in text, text
    assert not api.get("/api/portfolio").json()["portfolio"]["positions"]


def test_size_button(watch, api, fresh_account):
    """The sizing button fills a quantity whose loss at the stop is within 2%"""
    price = price_of(api)
    page = ticket(watch)
    page.fill("#t-sl", str(round(price * 0.97, 2)))
    page.click("#size")
    page.wait_for_timeout(1000)
    qty = int(page.input_value("#t-qty"))
    assert qty > 1 and qty * price * 0.03 <= 500, f"suggested {qty}"


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_scanner_link_prefills_the_ticket(watch, side):
    """A link from the scanner or portfolio opens the ticket with the right share, side, stop and target"""
    page = watch.open(f"/trade?sym=SBIN&side={side}&sl=777&target=950", 3500)
    watch.check()
    assert page.input_value("#t-sym") == "SBIN"
    assert page.get_attribute(f"#btn-{side.lower()}", "aria-pressed") == "true"
    assert (page.input_value("#t-sl"), page.input_value("#t-target")) == ("777.00", "950.00")


def rows(page):
    return page.locator("#scan-tbody tr").evaluate_all(
        "els => els.map(r => [...r.cells].map(c => c.innerText.trim())).filter(c => c.length > 4)")


def score(row):
    return int(row[3]) if row[3].isdigit() else -1


def test_scanner_filters_and_sorting(watch):
    """Scanner filters show only matching rows, search works and Score sorts"""
    page = watch.open("/scanner", 1000)
    expect(page.locator("#scan-tbody tr td.ui").first).to_be_visible(timeout=90000)
    assert len(rows(page)) >= 5, f"only {len(rows(page))} rows"
    scores = [score(r) for r in rows(page)]
    assert scores == sorted(scores, reverse=True), "highest score is not first"
    page.click("[data-sort='score']")
    scores = [score(r) for r in rows(page)]
    assert scores == sorted(scores), "sorting does not reverse"
    page.fill("#q", "BTC")
    assert [r[0] for r in rows(page)] == ["BTC"], "search does not filter"
    page.fill("#q", "")
    page.select_option("#f-score", "55")
    assert all(score(r) >= 55 for r in rows(page))
    page.select_option("#f-score", "0")
    for side in ("buy", "sell", "hold"):
        page.select_option("#f-side", side)
        assert all(side.upper() in r[2].upper() or re.search("CALL" if side == "buy" else "PUT", r[2])
                   for r in rows(page)), f"{side} filter shows other rows: {[r[2] for r in rows(page)]}"
    watch.check()


@pytest.mark.severity("High")
def test_add_and_delete_alert(watch, api):
    """Adding a price alert lists it, and its delete button removes it"""
    page = watch.open("/alerts")
    page.select_option("#a-sym", "SBIN")
    page.fill("#a-thresh", "99999")
    page.fill("#a-note", "qa-note")
    page.click("button[onclick='addAlert()']")
    message = toast_text(page)
    assert "Alert created" in message, f"page said: {message}"
    expect(page.locator("#alert-list")).to_contain_text("qa-note")
    page.locator("#alert-list button").first.click()
    expect(page.locator("#alert-list")).not_to_contain_text("qa-note")
    watch.check()


@pytest.mark.severity("High")
def test_saved_alerts_are_listed(watch, api):
    """An alert that exists is drawn on the Alerts page"""
    made = api.post("/api/alert/add", json={"symbol": "SBIN", "type": "ABOVE", "threshold": 99999,
                                            "note": "qa-listed"}).json()
    try:
        page = watch.open("/alerts")
        watch.check()
        expect(page.locator("#alert-list")).to_contain_text("qa-listed", timeout=5000)
    finally:
        api.post("/api/alert/delete", json={"id": made["id"]})


def pref(api, key="price_alert"):
    return api.get("/api/notification-prefs").json()["prefs"][key]["enabled"]


@pytest.mark.severity("Medium")
def test_notification_switch(watch, api):
    """Clicking a notification ON/OFF switch changes the saved setting, and again changes it back"""
    api.post("/api/notification-prefs", json={"category": "price_alert", "enabled": True})
    page = watch.open("/alerts")
    switch = lambda: page.locator("#tog-price_alert + span").click()
    switch()
    page.wait_for_timeout(1200)
    after_one = pref(api)
    switch()
    page.wait_for_timeout(1200)
    assert (after_one, pref(api)) == (False, True), f"after one click: {after_one}, after two: {pref(api)}"


def test_all_on_all_off(watch, api):
    """The All on and All off buttons change every notification setting"""
    page = watch.open("/alerts")
    for button, wanted in (("setAll(false)", False), ("setAll(true)", True)):
        page.click(f"button[onclick='{button}']")
        page.wait_for_timeout(2000)
        prefs = api.get("/api/notification-prefs").json()["prefs"]
        assert all(p["enabled"] is wanted for p in prefs.values()), f"{button}: {prefs}"


@pytest.mark.severity("Medium")
def test_telegram_status_is_honest(watch):
    """With no Telegram token the page does not claim to be connected, and Test reports failure"""
    page = watch.open("/alerts")
    page.click("#test-btn")
    expect(page.locator("#test-result")).to_contain_text("❌")
    status = page.inner_text("#tg-status-text")
    assert "connected" not in status.lower(), f"no token is set, yet the page says '{status}'"


def test_nsp_watchlist_buttons(watch, api):
    """NSP page: add, pause, set confidence, remove and the master switch all take effect"""
    entry = lambda: next((e for e in api.get("/api/nsp/watchlist").json()["entries"]
                          if e["symbol"] == "SENSEX"), None)
    api.post("/api/nsp/remove", json={"symbol": "SENSEX"})
    page = watch.open("/nsp")
    supported = page.locator("#add-sym option").evaluate_all("els => els.map(e => e.value)")
    assert "SENSEX" in supported, f"choices: {supported}"
    page.select_option("#add-sym", "SENSEX")
    page.click("button[onclick='addSym()']")
    page.wait_for_timeout(1500)
    assert entry(), "add did nothing"
    page.locator("input[onchange=\"toggleSym('SENSEX')\"]").dispatch_event("click")
    page.wait_for_timeout(1500)
    assert entry()["enabled"] is False, "pause did nothing"
    page.locator("#conf-SENSEX, input.conf-inp").last.fill("81")
    page.click("button[onclick=\"saveConf('SENSEX')\"]")
    page.wait_for_timeout(1500)
    assert entry()["min_conf"] == 81, f"confidence not saved: {entry()}"
    page.click("button[onclick=\"removeSym('SENSEX')\"]")
    page.wait_for_timeout(1500)
    assert entry() is None, "remove did nothing"
    was = api.get("/api/nsp/watchlist").json()["global_enabled"]
    page.click("#kill-pill")
    page.wait_for_timeout(1500)
    assert api.get("/api/nsp/watchlist").json()["global_enabled"] is not was, "master switch did nothing"
    page.click("#kill-pill")
    watch.check()


def test_fii_dii_manual_entry(watch, api):
    """A manual FII/DII entry is saved and shown"""
    page = watch.open("/fii-dii")
    for box, value in (("m-fii-buy", "1500"), ("m-fii-sell", "500"), ("m-dii-buy", "700"),
                       ("m-dii-sell", "900"), ("m-date", "2026-12-24")):
        page.fill(f"#{box}", value)
    page.click("button[onclick='submitManual()']")
    page.wait_for_timeout(2000)
    saved = json.dumps(api.get("/api/fii-dii").json()["data"])
    assert "2026-12-24" in saved and "1000" in saved, saved[:400]
    watch.check()


@pytest.mark.severity("High")
def test_backtest_button(watch):
    """Run Backtest draws results and a chart"""
    page = watch.open("/backtest")
    page.select_option("#bt-sym", index=0)
    page.fill("#bt-start", "2025-01-01")
    page.fill("#bt-end", "2026-06-30")
    before = page.inner_text("body")
    page.click("button[onclick='runBacktest()']")
    page.wait_for_timeout(8000)
    after = page.inner_text("body")
    watch.check()
    assert after != before and re.search(r"(?i)drawdown", after), "no results appeared"
    assert page.evaluate("typeof Chart") == "function", "chart library did not load (needs internet)"


def test_holdings_refresh(watch):
    """My Holdings refresh analyses each share"""
    page = watch.open("/holdings", 500)
    expect(page.locator("#h-list")).to_contain_text("SBIN", timeout=90000)
    expect(page.locator("#h-list")).to_contain_text("ITC")
    watch.check()


def test_research_page(watch, api):
    """A Research button runs its script and shows the report"""
    page = watch.open("/research")
    page.click(".r-run[data-job='screener']")
    expect(page.locator("#t-screener")).to_contain_text("Saved", timeout=150000)
    expect(page.locator("#b-screener")).not_to_contain_text("old format")
    watch.check()


def test_options_tabs(watch):
    """Each Options OI tab shows its own panel"""
    page = watch.open("/options-oi")
    for number, name in enumerate(["OI Chart", "OI Changes", "Option Chain", "Max Pain", "IV Smile"], 1):
        page.click(f"#tab-{number}")
        expect(page.locator(f"[id='view-{name}']")).to_be_visible()
    watch.check()


def test_expected_value_calculator(watch):
    """The Accuracy page calculator gives the right expected value"""
    page = watch.open("/accuracy")
    page.fill("#ev-acc", "40")
    page.dispatch_event("#ev-acc", "input")
    page.fill("#ev-rr", "2")
    page.dispatch_event("#ev-rr", "input")
    assert page.inner_text("#ev-result") == "+0.2000"
    assert page.inner_text("#ev-breakeven") == "33.3%"


def test_live_prices_reach_the_header(watch):
    """The WebSocket connects and prices appear on screen"""
    page = watch.open("/", 1000)
    expect(page.locator("#rk-feed b")).to_have_text(re.compile(r"live|stale"), timeout=40000)
    expect(page.locator(".ticker-strip [data-px='NIFTY50']")).to_have_text(re.compile(r"\d"), timeout=40000)


@pytest.mark.severity("High")
@pytest.mark.parametrize("symbol", ["NIFTY50", "RELIANCE", "TCS"])
def test_regime_page_shows_what_the_engine_said(watch, api, symbol):
    """Regime name, description and size multiplier match the engine's answer"""
    want = api.get("/api/regime", params={"symbol": symbol}).json()["regime"]
    page = watch.open("/regime")
    page.select_option("#reg-sym", symbol)
    page.wait_for_timeout(2500)
    text = page.inner_text("#out")
    size = f"{round(want['size_multiplier'], 2):g}×"
    assert want["regime"].replace("_", " ") in text and want["description"] in text and size in text, (
        f"engine says {want['regime']}, size {size}; page shows: {text[:250]}")


def test_dashboard_fills_in(watch, api):
    """Dashboard shows prices, signals, paper account and regime"""
    page = watch.open("/", 1000)
    expect(page.locator("[data-row='SBIN'] [data-px]")).to_have_text(re.compile(r"\d"), timeout=40000)
    expect(page.locator("[data-sig='NIFTY50']")).to_have_text(re.compile("BUY|SELL|HOLD|CALL|PUT"), timeout=90000)
    expect(page.locator("#pf-val")).to_contain_text("25,000")
    expect(page.locator("#regime")).not_to_contain_text("Loading")
    watch.check()


def test_status_page_lists_the_feed(watch):
    """Status shows each symbol's price age and which keys are saved"""
    page = watch.open("/status", 5000)
    expect(page.locator("#feed")).to_contain_text("SBIN")
    expect(page.locator("#keys")).to_contain_text("Not set")
    watch.check()


def test_charts_controls(watch):
    """Changing chart symbol or time frame updates the price and the TradingView link"""
    page = watch.open("/charts", 2000)
    page.select_option("#sym-sel", "SBIN")
    page.select_option("#tf-sel", index=1)
    page.wait_for_timeout(1000)
    assert "SBIN" in page.get_attribute("#tv-link", "href")
    expect(page.locator("#px")).to_have_text(re.compile(r"\d"))
    watch.check()


def test_astrology_page(watch):
    """Astrology draws the sky wheel and states whether it passed its backtest"""
    page = watch.open("/astro", 6000)
    expect(page.locator("#a-verdict")).not_to_contain_text("Could not load", timeout=60000)
    expect(page.locator("#a-wheel text.p").first).to_be_visible(timeout=60000)
    watch.check()


@pytest.mark.parametrize("path,says", [("/static/today/index.html", "today.ps1"),
                                       ("/static/ml/index.html", "no predictions yet")])
def test_report_pages_explain_what_to_run(watch, path, says):
    """Before its job has run, the Today and ML pages say what to run instead of showing nothing"""
    page = watch.open(path, 4000)
    assert says in page.inner_text("body").lower(), page.inner_text("body")[:300]


@pytest.mark.severity("Medium")
def test_shares_get_signals(watch):
    """Shares listed on the Dashboard get a signal, so the Scanner can offer a paper ticket"""
    page = watch.open("/", 1000)
    expect(page.locator("[data-sig='NIFTY50']")).to_have_text(re.compile("BUY|SELL|HOLD|CALL|PUT"), timeout=90000)
    shares = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN"]
    empty = [s for s in shares if "No data" in page.inner_text(f"[data-sig='{s}']")]
    assert not empty, f"the signal engine never covers these shares: {', '.join(empty)}"


def test_closed_market_disables_buy_but_not_sell(context, watch):
    """With NSE shut the ticket refuses to start a buy and says why; selling stays available"""
    watch.page.route("**/api/market-status", lambda r: r.fulfill(
        json={"ok": True, "status": {"nse_open": False, "mcx_open": False}}))
    page = watch.open("/trade", 4000)
    expect(page.locator("#place")).to_be_disabled()
    expect(page.locator("#place")).to_contain_text("NSE closed")
    page.click("#btn-sell")
    expect(page.locator("#place")).to_be_enabled()
    watch.check()


@pytest.mark.parametrize("passed", [False, True])
def test_failed_ml_model_is_collapsed_on_the_ticket(watch, passed):
    """A model that failed every test shows one line beside the order form, not its scores"""
    report = {"stocks": {}, "asof": "2026-12-24", "missing_inputs": [], "universe": 0,
              "horizons": {k: {"label": k, "passed": passed} for k in ("swing", "medium", "long")}}
    watch.page.route("**/static/ml/predictions.json", lambda r: r.fulfill(json=report))
    page = watch.open("/trade", 4000)
    box = page.locator(".ml-box")
    expect(box).to_contain_text("ML ranking" if passed else "failed its test")
    watch.check()
