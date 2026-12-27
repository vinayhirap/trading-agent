"""Read-only health checks of YOUR data files. Prints counts and verdicts only, never contents."""
import json

import numpy as np
import pandas as pd
import pytest

from qa import sandbox

DATA = sandbox.PROJECT / "data"


def load(name):
    path = DATA / name
    if not path.exists():
        pytest.skip(f"data/{name} does not exist yet")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["paper_trades.json", "price_alerts.json", "nsp_watchlist.json",
                                  "notification_prefs.json", "learning_v2.json", "groww_portfolio.json",
                                  "fii_dii_history.json", "dashboard_auth.json"])
def test_file_is_readable(name):
    """Saved file is valid JSON"""
    path = next(iter(DATA.rglob(name)), None)
    if not path:
        pytest.skip(f"{name} does not exist yet")
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        pytest.fail(f"{name} is damaged", pytrace=False)


@pytest.mark.severity("Critical")
def test_paper_account_adds_up():
    """Cash, positions and profit in your paper account agree with each other"""
    d = load("paper_trades.json")
    cash = d["initial_capital"] + sum(t["net_cost"] * (1 if t["side"] == "SELL" else -1) for t in d["trade_log"])
    ok_cash = abs(cash - d["cash"]) <= 1
    held = {}
    for t in d["trade_log"]:
        held[t["symbol"]] = held.get(t["symbol"], 0) + t["quantity"] * (1 if t["side"] == "BUY" else -1)
    ok_held = {s: q for s, q in held.items() if q} == {s: p["quantity"] for s, p in d["positions"].items()}
    assert ok_cash, "cash does not match the trade log"
    assert ok_held, "open positions do not match the trade log"


@pytest.mark.severity("High")
def test_paper_positions_have_stops():
    """Every open paper position has a stop, and there are no more than three"""
    positions = list(load("paper_trades.json")["positions"].values())
    missing = sum(1 for p in positions if not p.get("stop_loss"))
    assert not missing, f"{missing} position(s) without a stop"
    assert len(positions) <= 3, f"{len(positions)} positions open"


@pytest.mark.severity("High")
def test_candle_cache_is_sane():
    """Cached candles have no duplicate dates, impossible prices or unreadable files"""
    files = list((DATA / "processed").rglob("*.parquet"))
    if not files:
        pytest.skip("no cached candles yet")
    bad = []
    for path in files:
        try:
            df = pd.read_parquet(path)
            problems = [text for text, found in (
                ("duplicate dates", df.index.duplicated().any()),
                ("out of order", not df.index.is_monotonic_increasing),
                ("price <= 0", (df[["open", "high", "low", "close"]] <= 0).any().any()),
                ("high below low", (df.high < df.low * 0.999).any()),
            ) if found]
            # A real rally jumps once. Two instruments mixed in one file jump back and forth, or by a multiple.
            ratio = df.close / df.close.shift()
            jumps = ratio[(ratio > 1.6) | (ratio < 0.4)]
            if len(jumps) >= 2 or ((jumps > 3) | (jumps < 1 / 3)).any():
                at = df.index.get_loc(np.log(jumps).abs().idxmax())
                problems.append(f"{len(jumps)} jump(s) that look like mixed-up data, largest on {df.index[at]:%d %b %Y}: "
                                f"{df.close.iloc[at - 1]:,.2f} to {df.close.iloc[at]:,.2f}")
        except Exception as error:
            problems = [type(error).__name__]
        if problems:
            bad.append(f"{path.name}: {', '.join(problems)}")
    assert not bad, f"{len(bad)} of {len(files)} files: " + "; ".join(bad[:8])


@pytest.mark.severity("Critical")
def test_logs_hold_no_secrets():
    """No password, key or token from .env appears in the log files"""
    from dotenv import dotenv_values
    env = sandbox.PROJECT / ".env"
    logs = [p for p in (sandbox.PROJECT / "logs").rglob("*") if p.is_file() and "qa" not in p.parts]
    if not env.exists() or not logs:
        pytest.skip("no .env or no log files")
    secrets = {k: v for k, v in dotenv_values(env).items()
               if v and len(v) >= 6 and any(w in k for w in ("KEY", "SECRET", "PASSWORD", "TOKEN", "TOTP"))}
    found = set()
    for path in logs:
        text = path.read_text(encoding="utf-8", errors="ignore")
        found |= {f"{key} in logs/{path.name}" for key, value in secrets.items() if value in text}
    assert not found, "delete these files and change the secret: " + ", ".join(sorted(found)[:6])
