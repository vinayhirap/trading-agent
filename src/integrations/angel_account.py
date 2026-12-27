"""
Angel One holdings and funds, READ ONLY. This module calls three read methods and nothing else.
"""
import json
from datetime import datetime
from pathlib import Path

from src.integrations.alerts import DATA_DIR, IST, ensure_dir


class AccountError(RuntimeError):
    pass


def connect():
    from src.data.adapters.angel_one_adapter import AngelOneAdapter
    adapter = AngelOneAdapter()
    if not adapter.connect():
        raise AccountError("Angel One did not connect. Check the ANGEL_ lines in .env.")
    return adapter._smart_api


def _call(api, method: str):
    try:
        reply = getattr(api, method)()
    except Exception as e:                        # the text may quote headers, keep the type only
        raise AccountError(f"Angel One {method} failed ({type(e).__name__}).") from None
    if not reply or not reply.get("status"):
        raise AccountError(f"Angel One {method} failed: {str((reply or {}).get('message'))[:120]}")
    return reply.get("data")


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def fetch(api) -> dict:
    holdings = (_call(api, "allholding") or {}).get("holdings") or []
    funds = _call(api, "rmsLimit") or {}
    positions = _call(api, "position") or []
    rows = [{"symbol": str(h.get("tradingsymbol", "")).removesuffix("-EQ"),
             "quantity": int(_num(h.get("quantity")) + _num(h.get("t1quantity"))),
             "average": _num(h.get("averageprice")), "last": _num(h.get("ltp"))} for h in holdings]
    for r in rows:
        r["value"] = r["last"] * r["quantity"]
        r["pnl"] = (r["last"] - r["average"]) * r["quantity"]
    return {"fetched": datetime.now(IST).isoformat(timespec="seconds"),
            "cash": _num(funds.get("availablecash")),
            "holdings": sorted(rows, key=lambda r: -r["value"]),
            "open_positions": sum(1 for p in positions if _num(p.get("netqty")) != 0)}


def sync(data_dir: Path = DATA_DIR, api=None) -> dict:
    account = fetch(api or connect())
    (ensure_dir(data_dir) / "angel_account.json").write_text(json.dumps(account), encoding="utf-8")
    return account


def load(data_dir: Path = DATA_DIR) -> dict | None:
    try:
        return json.loads((data_dir / "angel_account.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
