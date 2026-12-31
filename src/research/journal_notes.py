"""Plan and review notes for paper trades, and results by setup. The ledger itself is never changed."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from src.research.today import whole_trades

FILE = Path(__file__).resolve().parents[2] / "data" / "journal_notes.json"
FIELDS = {"plan": ("setup", "reason"), "review": ("followed", "note")}
_lock = threading.Lock()


def plan_key(symbol: str, entry_price: float) -> str:
    return f"{symbol}|{float(entry_price):.2f}"


def review_key(trade: dict) -> str:
    return "|".join(str(trade.get(k)) for k in ("symbol", "date", "quantity", "entry_price", "exit_price", "pnl"))


def load() -> dict:
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    return {kind: dict(data.get(kind) or {}) for kind in FIELDS}


def save(body: dict) -> None:
    kind, key = body.get("kind"), str(body.get("key") or "")
    if kind not in FIELDS or not key or len(key) > 200:
        raise ValueError("Unknown note")
    with _lock:
        data = load()                # a damaged file raises here, so it is never overwritten
        data[kind][key] = {f: str(body.get(f) or "").strip()[:200] for f in FIELDS[kind]}
        FILE.parent.mkdir(parents=True, exist_ok=True)
        part = FILE.with_suffix(".part")
        part.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(part, FILE)


def _group(rows: list, field: str, blank: str) -> list:
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get(field) or blank, []).append(r["pnl"])
    return [{"name": name, "trades": len(p), "net": round(sum(p), 2), "expectancy": round(sum(p) / len(p), 2),
             "win_rate": round(100 * sum(x > 0 for x in p) / len(p))} for name, p in sorted(groups.items())]


def view(portfolio) -> dict:
    notes = load()

    def joined(trade):
        key = review_key(trade)
        plan = notes["plan"].get(plan_key(trade["symbol"], trade["entry_price"]), {})
        return {**trade, **plan, **notes["review"].get(key, {}), "key": key}

    positions = getattr(portfolio, "positions", None) or {}
    open_rows = [{"symbol": s, "key": plan_key(s, p["entry_price"]),
                  **notes["plan"].get(plan_key(s, p["entry_price"]), {})} for s, p in positions.items()]
    closed = [joined(t) for t in portfolio.closed_trades]
    whole = [joined(t) for t in whole_trades(portfolio.closed_trades, positions)]
    return {"open": open_rows, "closed": closed[-15:][::-1],
            "by_setup": _group(whole, "setup", "not noted") if whole else [],
            "by_followed": _group(whole, "followed", "not reviewed") if whole else []}
