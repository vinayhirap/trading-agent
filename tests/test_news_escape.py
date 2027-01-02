"""Headlines and links come from outside feeds: the pages must never run them."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
HOSTILE = {"title": '<img src=x onerror=alert(1) ', "url": 'javascript:alert(1)', "source": "<b>x",
           "sentiment": "NEUTRAL", "impact": "<i>", "symbols": ["<u>"], "date": "<s>", "score": 0}

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def function(page, name):
    text = (WEB / "templates" / page).read_text(encoding="utf-8").replace("\r\n", "\n")
    return re.search(rf"^function {name}\(.*?^}}", text, re.S | re.M).group(0)


def run(script):
    app = (WEB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    helpers = "\n".join(line for line in app.splitlines() if line.startswith(("const esc ", "const link ")))
    return subprocess.run(["node", "-e", helpers + "\n" + script], capture_output=True, text=True,
                          check=True, encoding="utf-8").stdout


def safe(html):
    assert html and not re.search(r"<(img|b|i|u|s)[ >]|javascript:", html), html


def test_news_page():
    safe(run(f"""
        const A = [{json.dumps(HOSTILE)}]; let out = "";
        const box = {{value: "ALL", set innerHTML(v) {{ out += v; }}, set textContent(v) {{}}}};
        const text = {{value: ""}}, allArticles = A;
        const el = id => id === "filter-text" ? text : box;
        const newsTone = () => ["", "", ""], timeAgo = () => "", empty = () => "";
        {function("news.html", "filterNews")}
        {function("news.html", "renderMentioned")}
        {function("news.html", "renderImpact")}
        filterNews(); renderMentioned(); renderImpact(A); console.log(out);"""))


def test_holdings_news():
    r = {"symbol": "X", "sector": "S", "flags": [], "priced": False, "avg": None, "sell_cost": None,
         "verdict": "Hold", "value": 1, "why": [], "watch": [], "pillars": [], "tech": None, "news": [HOSTILE]}
    safe(run(f"""
        const TONE = {{}}, STATE = {{}}, hidden = false, rupees = String, rs = String, gain = String,
              pc = String, tone = () => "", list = a => a.join(""), taxLines = () => "", spark = () => "";
        {function("holdings.html", "card")}
        console.log(card({json.dumps(r)}));"""))


def test_holdings_warnings_and_sectors():
    """A flagged headline is copied into the warning box; sector names come from Yahoo."""
    report = {"version": 1, "source": "x", "generated_at": "T", "rows": [], "no_price": [], "checks": [],
              "warnings": [f"X: read it: {HOSTILE['title']}"], "sectors": [{"name": HOSTILE["title"], "weight": 1}]}
    out = run(f"""
        const els = {{}}; let out = "";
        const $ = id => els[id] || (els[id] = {{options: [], value: "", setAttribute() {{}},
            set innerHTML(v) {{ out = out.replace(els[id]["_h"] ?? "\\0", ""); els[id]["_h"] = v; out += v; }},
            get innerHTML() {{ return els[id]["_h"] || ""; }}, set textContent(v) {{}}}});
        let report = null; const hidden = false, VERSION = 1;
        const rs = String, gain = String, pc = String, rupees = String, tone = () => "", kpi = () => "",
              returns = () => "", drawList = () => {{}};
        const list = items => `<ul>${{items.map(i => `<li>${{i}}</li>`).join("")}}</ul>`;
        {function("holdings.html", "render")}
        render({json.dumps(report)}); console.log(out);""")
    assert "<li>" in out and "<img" not in out, out
