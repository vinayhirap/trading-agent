"""
Read holdings from the official Groww Trade API. Read only: no order code here.

Needs GROWW_TOTP_TOKEN and GROWW_TOTP_SECRET in .env (never commit them).
Request format checked against the growwapi 1.5.0 SDK on 26 Dec 2026.
"""
import os
import uuid
from pathlib import Path

import pyotp
import requests
from dotenv import dotenv_values

BASE = "https://api.groww.in/v1"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
KEYS = ("GROWW_TOTP_TOKEN", "GROWW_TOTP_SECRET")


class GrowwError(Exception):
    """Messages never contain the token, secret or response body."""


# where settled shares can sit, from Groww's holdings reply
_SETTLED = ("demat_free_quantity", "pledge_quantity", "demat_locked_quantity", "groww_locked_quantity",
            "repledge_quantity")

def credentials() -> tuple[str, str] | None:
    values = {**dotenv_values(ENV_FILE), **os.environ}
    token, secret = ((values.get(k) or "").strip() for k in KEYS)
    return (token, secret) if token and secret else None


def _headers(bearer: str) -> dict:
    return {"Authorization": f"Bearer {bearer}", "Content-Type": "application/json",
            "x-api-version": "1.0", "x-request-id": str(uuid.uuid4())}


def _json(response, step: str) -> dict:
    if response.status_code != 200:
        hint = {401: "check the two keys in .env", 403: "check API access on Groww's Trade API page",
                429: "too many requests, wait a minute"}.get(response.status_code, "try again later")
        raise GrowwError(f"Groww {step} failed (HTTP {response.status_code}): {hint}.")
    data = response.json()
    if data.get("status") == "FAILURE":
        raise GrowwError(f"Groww {step} failed: {data.get('error', {}).get('code', 'unknown')}.")
    return data.get("payload", data)


def fetch_holdings() -> list[dict]:
    creds = credentials()
    if not creds:
        raise GrowwError(f"Add {KEYS[0]} and {KEYS[1]} to {ENV_FILE}")
    token, secret = creds
    try:
        code = pyotp.TOTP(secret.replace(" ", "")).now()
    except Exception:
        raise GrowwError(f"{KEYS[1]} is not a valid TOTP secret.") from None
    try:
        access = _json(requests.post(f"{BASE}/token/api/access", headers=_headers(token),
                                     json={"key_type": "totp", "totp": code}, timeout=15), "login")["token"]
        payload = _json(requests.get(f"{BASE}/holdings/user", headers=_headers(access), timeout=15),
                        "holdings request")
        rows = payload["holdings"]
    except requests.RequestException as e:
        raise GrowwError(f"Could not reach Groww ({type(e).__name__}).") from None
    except (KeyError, ValueError):
        raise GrowwError("Groww sent an unexpected reply. The API may have changed.") from None

    holdings = []
    for row in rows:
        symbol = str(row.get("trading_symbol") or "").strip().upper()
        symbol = symbol.removesuffix("-EQ").removesuffix("-BE").removesuffix("-BZ")
        quantity, average = float(row.get("quantity") or 0), float(row.get("average_price") or 0)
        unsettled = float(row.get("t1_quantity") or 0)
        # Groww's docs do not say whether quantity includes T1, so work it out from the other counts
        settled = sum(float(row.get(k) or 0) for k in _SETTLED)
        included = bool(unsettled and settled and abs(quantity - settled - unsettled) < 1e-6)
        excluded = bool(unsettled and (not quantity or (settled and abs(quantity - settled) < 1e-6)))
        if excluded:
            quantity += unsettled
        if symbol and quantity > 0:          # average 0 (bonus, transfer) is still a share you own
            item = {"symbol": symbol, "name": symbol, "quantity": quantity, "avg_buy_price": average}
            if unsettled and not (included or excluded):
                item["t1_quantity"] = unsettled          # could not tell: the page asks you to check
            holdings.append(item)
    return holdings
