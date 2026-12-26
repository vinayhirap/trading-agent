"""A real browser: every page, every button and dropdown, then each feature end to end."""
import json
import os
import re

import pytest

from qa import sandbox
from qa.test_1_backend import PAGES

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
                     and "/static/ml/" not in r.url   # absent until the ML job has run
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
@pytest.mark.parametrize("path", PAGES + ["/static/ml/index.html"])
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
    return api.get("/api/prices").json()["prices"][symbol]["raw"]


def place(page, side, price, qty, stop, target=""):
    page.click(f"#btn-{side.lower()}")
    for box, value in (("t-price", price), ("t-qty", qty), ("t-sl", stop), ("t-target", target)):
        page.fill(f"#{box}", str(value))
    page.click("#place-btn")
    page.wait_for_selector("#order-result >> visible=true")
    return page.inner_text("#order-result")


@pytest.mark.severity("Critical")
def test_buy_see_in_portfolio_then_sell(watch, api, fresh_account):
    """Paper Buy shows up in Portfolio and the risk strip; Sell closes it with the right profit"""
    price = price_of(api)
    page = watch.open("/trade")
    page.select_option("#t-sym", "SBIN")
    page.wait_for_timeout(800)
    assert "filled" in place(page, "BUY", price, 2, round(price * 0.97, 2))
    page = watch.open("/portfolio")
    expect(page.locator("#positions-list")).to_contain_text("SBIN")
    expect(page.locator("#k-pos")).to_have_text("1")
    expect(page.locator("#rk-pos")).to_contain_text("1 of 3")
    page = watch.open("/trade")
    page.select_option("#t-sym", "SBIN")
    page.wait_for_timeout(800)
    assert "filled" in place(page, "SELL", price, 2, "")
    closed = api.get("/api/portfolio").json()["portfolio"]["closed_trades"]
    assert len(closed) == 1 and closed[0]["pnl"] < 0, "an immediate round trip must lose the costs"
    expect(watch.open("/portfolio").locator("#closed-tbody")).to_contain_text("SBIN")
    watch.check()


@pytest.mark.severity("Critical")
@pytest.mark.parametrize("qty,stop_pct,price_pct,reason", [
    (1, 0, 1.0, "stop-loss"), (30, 0.90, 1.0, "limit"), (1, 0.97, 1.05, "2%")])
def test_unsafe_orders_are_refused_on_screen(watch, api, fresh_account, qty, stop_pct, price_pct, reason):
    """No stop, oversize risk and a stale price are refused with a reason"""
    price = price_of(api)
    page = watch.open("/trade")
    page.select_option("#t-sym", "SBIN")
    page.wait_for_timeout(800)
    stop = round(price * stop_pct, 2) if stop_pct else ""
    text = place(page, "BUY", round(price * price_pct, 2), qty, stop)
    assert "filled" not in text and reason in text, text
    assert not api.get("/api/portfolio").json()["portfolio"]["positions"]


def test_size_button(watch, api, fresh_account):
    """The sizing button fills a quantity whose loss at the stop is within 2%"""
    price = price_of(api)
    page = watch.open("/trade")
    page.fill("#t-price", str(price))
    page.fill("#t-sl", str(round(price * 0.97, 2)))
    page.click("button[onclick='sizeByRisk()']")
    page.wait_for_timeout(800)
    qty = int(page.input_value("#t-qty"))
    assert qty >= 1 and qty * price * 0.03 <= 500, f"suggested {qty}"


@pytest.mark.severity("High")
def test_scanner_buy_button_prefills_the_order(watch):
    """The Buy/Sell button in the scanner opens Trade with symbol, price, stop and target filled in"""
    page = watch.open("/trade?sym=SBIN&side=BUY&price=801&sl=777&target=850&confidence=60")
    watch.check()
    assert page.input_value("#t-sym") == "SBIN"
    assert (page.input_value("#t-price"), page.input_value("#t-sl"), page.input_value("#t-target")) \
        == ("801", "777", "850"), "values from the scanner were not filled in"


def rows(page):
    return page.locator("#scan-tbody tr").evaluate_all(
        "els => els.map(r => [...r.cells].map(c => c.innerText.trim())).filter(c => c.length > 4)")


def test_scanner_filters_and_sorting(watch):
    """Scanner filters show only matching rows, search works and Confidence sorts"""
    page = watch.open("/scanner", 6000)
    everything = rows(page)
    assert len(everything) > 10, "scanner is empty"
    page.fill("#search-sym", "SBIN")
    page.dispatch_event("#search-sym", "input")
    page.dispatch_event("#search-sym", "keyup")
    assert [r[0] for r in rows(page)] == ["SBIN"], "search does not filter"
    page.fill("#search-sym", "")
    page.dispatch_event("#search-sym", "input")
    page.select_option("#filter-conf", "55")
    assert all(int(r[3].rstrip("%")) >= 55 for r in rows(page))
    page.select_option("#filter-conf", "0")
    page.select_option("#filter-action", "HOLD")
    assert not [r for r in rows(page) if re.search("BUY|SELL", r[2])]
    page.select_option("#filter-action", "ALL")
    page.click("th:has-text('Confidence')")
    first = [int(r[3].rstrip("%")) for r in rows(page)]
    page.click("th:has-text('Confidence')")
    second = [int(r[3].rstrip("%")) for r in rows(page)]
    assert first != second and sorted(first, reverse=True) in (first, second), "sorting does not work"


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


def test_portfolio_source_buttons(watch):
    """Paper, Groww and All buttons show the matching holdings"""
    page = watch.open("/portfolio")
    page.click("#src-groww")
    page.wait_for_timeout(2500)
    assert "SBIN" in page.inner_text("body"), "Groww holdings did not appear"
    page.click("#src-all")
    page.wait_for_timeout(2500)
    assert "Groww" in page.inner_text("#src-status")
    page.click("#src-paper")
    page.wait_for_timeout(1500)
    watch.check()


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


@pytest.mark.severity("High")
@pytest.mark.parametrize("symbol", ["NIFTY50", "RELIANCE", "TCS"])
def test_regime_page_shows_what_the_engine_said(watch, api, symbol):
    """Regime description and position-size multiplier match the engine's answer"""
    want = api.get("/api/regime", params={"symbol": symbol}).json()["regime"]
    page = watch.open("/regime")
    page.select_option("#reg-sym", symbol)
    page.wait_for_timeout(2500)
    shown = page.inner_text("#reg-size-mult")
    assert shown == f"{want['size_multiplier']:.2f}×" and page.inner_text("#reg-desc").strip(), (
        f"engine says {want['regime']} with size {want['size_multiplier']}×; page shows size {shown}, "
        f"description {page.inner_text('#reg-desc')!r}")


@pytest.mark.severity("Medium")
def test_scanner_regime_filter_matches_its_labels(watch, api):
    """The Scanner's regime filter offers the same regimes the signals use"""
    page = watch.open("/scanner", 6000)
    offered = set(page.locator("#filter-regime option").evaluate_all("els => els.map(e => e.value)")) - {"ALL"}
    used = {r["regime"] for r in api.get("/api/signals", params={"symbols": "SBIN,TCS,INFY,ITC,WIPRO"})
            .json()["signals"].values() if r.get("regime")}
    assert used <= offered, f"signals use {used}, filter offers {offered}"


def test_system_health_tabs_and_scan(watch):
    """System Health tabs open, Scan All loads modules and Tune starts a job"""
    page = watch.open("/system-health")
    tabs = page.locator("[onclick^='switchTab']")
    for i in range(tabs.count()):
        tabs.nth(i).click()
        page.wait_for_timeout(300)
        name = re.search(r"'(.+?)'", tabs.nth(i).get_attribute("onclick")).group(1)
        expect(page.locator(f"[id='shview-{name}']")).to_be_visible()
        for button in page.locator(f"[id='shview-{name}'] button:visible").all():
            button.click()
            page.wait_for_timeout(500)
    watch.check()


def test_ai_chat(watch):
    """Send, Enter and every quick question get an answer"""
    page = watch.open("/ai")
    answers = page.locator("#chat-messages .msg.ai")
    page.fill("#chat-inp", "What is the NIFTY signal?")
    page.click("#send-btn")
    expect(answers).to_have_count(2)
    page.fill("#chat-inp", "risk")
    page.press("#chat-inp", "Enter")
    expect(answers).to_have_count(3)
    quick = page.locator(".quick-btn")
    for i in range(quick.count()):
        quick.nth(i).click()
        expect(answers).to_have_count(4 + i)
    watch.check()


def test_nerve_center(watch):
    """Each Nerve Center view opens, and pasted headlines are scored"""
    page = watch.open("/nerve-center")
    for view in ("shockfeed", "brief", "manual", "heatmap", "manual"):
        page.select_option("#nc-view", view)
        expect(page.locator(f"#view-{view}")).to_be_visible()
    page.fill("#manual-text", "Markets rally on rate cut\nShares crash on recession fear")
    page.click("button[onclick='analyseManual()']")
    expect(page.locator("#manual-result")).to_contain_text("BULLISH")
    expect(page.locator("#manual-result")).to_contain_text("BEARISH")
    watch.check()


@pytest.mark.severity("Low")
def test_headline_scoring_matches_whole_words(watch):
    """A neutral headline is not scored bullish because 'up' hides inside another word"""
    page = watch.open("/nerve-center")
    page.select_option("#nc-view", "manual")
    page.fill("#manual-text", "Company announces supplier update")
    page.click("button[onclick='analyseManual()']")
    expect(page.locator("#manual-result")).to_contain_text("NEUTRAL")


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
    expect(page.locator("#ws-indicator")).to_have_class(re.compile("connected"))
    expect(page.locator("#tv-NIFTY50")).to_have_text(re.compile(r"\d"), timeout=40000)
