"""Checks on the pages' own code. No browser or network needed."""
import re
from pathlib import Path

import web.main as main

WEB = Path(__file__).resolve().parents[1] / "web"
APP_JS = (WEB / "static/js/app.js").read_text(encoding="utf-8")
PAGES = {p.stem: p.read_text(encoding="utf-8") for p in (WEB / "templates").glob("*.html")}
DECLARED = re.compile(r"^(?:const|let|var|async function|function|class)\s+([A-Za-z_$][\w$]*)", re.M)
REMOVED = ("ai", "nerve_center", "system_health", "crude", "timing")


def test_no_page_redeclares_a_shared_name():
    # a second top-level const or function of the same name stops the page's whole script
    shared = set(DECLARED.findall(APP_JS))
    scoped = re.compile(r"<script>\n\{.*?\n\}\n</script>", re.S)   # block-scoped scripts cannot clash
    clashes = {name: sorted(shared & set(DECLARED.findall(scoped.sub("", text)))) for name, text in PAGES.items()}
    assert not {k: v for k, v in clashes.items() if v}


def test_removed_pages_redirect_and_are_not_linked():
    for name in REMOVED:
        assert 'http-equiv="refresh"' in PAGES[name]
    for path in ("/ai", "/nerve-center", "/system-health", "/crude", "/timing"):
        assert f'"{path}"' not in PAGES["base"]


def test_order_ticket_offers_only_symbols_the_server_accepts():
    listed = re.search(r"const PAPER_SYMS = \[(.*?)\];", APP_JS).group(1)
    assert set(re.findall(r'"(\w+)"', listed)) <= main.PAPER_SYMBOLS


def test_pages_do_not_invent_data():
    assert "1.03" not in PAGES["crude"]                 # Brent was WTI times 1.03
    assert "dampen" not in PAGES["events"].lower()      # no such feature exists
    assert "40% of weeks" not in PAGES["options_oi"]


def test_no_unresolved_merge_markers():
    # markers in a template are drawn on screen with both versions of the page
    root = WEB.parent
    marked = re.compile(r"^(<{7}|>{7})( |$)", re.M)
    files = [p for d in ("web", "src", "config", "scripts", "tests") for p in (root / d).rglob("*")
             if p.suffix in {".py", ".html", ".js", ".css", ".ps1"}]
    bad = [str(p.relative_to(root)) for p in files if marked.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert not bad, f"unresolved merge markers in {bad}"
