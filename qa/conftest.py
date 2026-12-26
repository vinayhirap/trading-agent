import json
import platform
import subprocess
from collections import defaultdict
from datetime import datetime

import pytest

from qa import sandbox

REPORT_DIR = sandbox.PROJECT / "logs" / "qa"
SEVERITY = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def pytest_addoption(parser):
    parser.addoption("--live", action="store_true", help="also check real feeds (needs internet and .env)")


def pytest_configure(config):
    config.addinivalue_line("markers", "severity(level): how bad a failure of this check is")
    config._qa = []


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    srv = sandbox.Server(sandbox.build(tmp_path_factory.mktemp("app"), offline=True), "offline")
    srv.start()
    yield srv
    srv.stop()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "server_offline.log").write_text(srv.log_text(), encoding="utf-8")


@pytest.fixture(scope="session")
def api(server):
    client = server.client()
    yield client
    client.close()


@pytest.fixture
def fresh_account(server):
    (server.folder / "data" / "paper_trades.json").unlink(missing_ok=True)
    yield
    (server.folder / "data" / "paper_trades.json").unlink(missing_ok=True)


# ── Report ───────────────────────────────────────────────────────────────────
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if report.when == "call" or (report.outcome != "passed" and report.when == "setup"):
        marker = item.get_closest_marker("severity")
        detail = ""
        if report.failed:
            crash = getattr(report.longrepr, "reprcrash", None)
            detail = (crash.message if crash else str(report.longrepr)).strip()[:700]
        elif report.skipped:
            detail = str(report.longrepr[-1])[:200]
        item.config._qa.append({
            "area": item.module.__name__.split(".")[-1].split("_", 2)[-1],
            "check": item.name, "about": (item.function.__doc__ or "").strip().split("\n")[0],
            "result": "PASS" if report.passed else "FAIL" if report.failed else "SKIP",
            "severity": (marker.args[0] if marker else "Medium") if report.failed else "",
            "detail": detail,
        })


def pytest_sessionfinish(session):
    rows = session.config._qa
    if not rows:
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=sandbox.PROJECT,
                            capture_output=True, text=True).stdout.strip()
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r["area"]][r["result"]] += 1
    out = [f"# QA report, {datetime.now():%d %b %Y %H:%M}",
           f"Commit {commit} | {platform.system()} | Python {platform.python_version()}", "",
           "| Area | Pass | Fail | Skip |", "|---|---|---|---|"]
    out += [f"| {a} | {c['PASS']} | {c['FAIL']} | {c['SKIP']} |" for a, c in counts.items()]
    failed = sorted((r for r in rows if r["result"] == "FAIL"), key=lambda r: SEVERITY[r["severity"]])
    out += ["", f"## Failures ({len(failed)})"]
    for r in failed:
        out += ["", f"### {r['severity']}: {r['about'] or r['check']}", f"`{r['area']}::{r['check']}`",
                "```", r["detail"], "```"]
    out += ["", "## Every check", "| Result | Area | Check | What it proves |", "|---|---|---|---|"]
    out += [f"| {r['result']} | {r['area']} | {r['check']} | "
            f"{(r['about'] + (' — ' + r['detail'] if r['result'] == 'SKIP' else '')).replace('|', '/')} |"
            for r in rows]
    (REPORT_DIR / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (REPORT_DIR / "report.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nQA report: {REPORT_DIR / 'report.md'}")
