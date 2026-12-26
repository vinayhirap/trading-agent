"""
Single-user password login for the local dashboard.

The salted password hash and the cookie-signing key live in data/dashboard_auth.json
(not in git). Forgot the password: delete that file and set a new one.
"""
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

AUTH_PATH     = Path(__file__).resolve().parents[1] / "data" / "dashboard_auth.json"
COOKIE        = "session"
SESSION_HOURS = 12
MIN_LENGTH    = 8
MAX_FAILURES  = 5
LOCK_SECONDS  = 300
ITERATIONS    = 600_000
OPEN_PATHS    = {"/login", "/favicon.ico"}

_failures = {"count": 0, "until": 0.0}
router = APIRouter()


def _load() -> dict | None:
    """None only when no password was ever set. A damaged file raises, so nothing opens up."""
    if not AUTH_PATH.exists():
        return None
    return json.loads(AUTH_PATH.read_text())


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS).hex()


def _sign(key: str, text: str) -> str:
    return hmac.new(bytes.fromhex(key), text.encode(), "sha256").hexdigest()


def set_password(password: str) -> None:
    salt = secrets.token_hex(16)
    AUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUTH_PATH.write_text(json.dumps({"salt": salt, "hash": _hash(password, salt),
                                     "key": secrets.token_hex(32)}))


def check_password(password: str) -> bool:
    data = _load()
    return bool(data) and hmac.compare_digest(_hash(password, data["salt"]), data["hash"])


def new_token() -> str:
    body = f"{int(time.time()) + SESSION_HOURS * 3600}.{secrets.token_hex(8)}"
    return f"{body}.{_sign(_load()['key'], body)}"


def logged_in(token: str | None) -> bool:
    data = _load()
    if not data or not token or token.count(".") != 2:
        return False
    body, signature = token.rsplit(".", 1)
    if not hmac.compare_digest(signature.encode(), _sign(data["key"], body).encode()):
        return False
    return int(body.split(".")[0]) > time.time()


def end_all_sessions() -> None:
    data = _load()
    if data:
        data["key"] = secrets.token_hex(32)
        AUTH_PATH.write_text(json.dumps(data))


async def require_login(request: Request, call_next):
    path = request.url.path
    if path in OPEN_PATHS or logged_in(request.cookies.get(COOKIE)):
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse(status_code=401, content={"ok": False, "error": "Please log in."})
    return RedirectResponse("/login", status_code=303)


def _page(message: str = "", status: int = 200) -> HTMLResponse:
    setup = _load() is None
    confirm = ('<label for="c">Repeat password</label><input id="c" name="confirm" type="password" '
               'autocomplete="new-password" required>') if setup else ""
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Log in</title><style>
:root{{color-scheme:dark}}body{{margin:0;min-height:100vh;display:grid;place-items:center;
background:#06060c;color:#e2e2f0;font-family:system-ui,sans-serif}}
form{{width:min(300px,90vw);display:flex;flex-direction:column;gap:10px}}
input,button{{padding:10px;border-radius:6px;border:1px solid #333350;background:#12121f;color:inherit;font-size:15px}}
button{{background:#2b5fd9;border:0;cursor:pointer}}label{{font-size:13px;color:#9a9ab8}}.msg{{color:#ffaa00;font-size:13px}}
</style></head><body><form method="post" action="/login">
<h2>{"Create a password" if setup else "Trading Agent"}</h2><div class="msg">{message}</div>
<label for="p">Password</label><input id="p" name="password" type="password" required autofocus
autocomplete="{"new-password" if setup else "current-password"}">{confirm}
<button type="submit">{"Save and log in" if setup else "Log in"}</button></form></body></html>""",
                        status_code=status)


@router.get("/login")
async def login_page():
    return _page()


@router.post("/login")
async def login(request: Request):
    form = parse_qs((await request.body()).decode("utf-8", "ignore"))
    password = form.get("password", [""])[0]
    if _load() is None:
        if len(password) < MIN_LENGTH:
            return _page(f"Use at least {MIN_LENGTH} characters.", 400)
        if password != form.get("confirm", [""])[0]:
            return _page("The passwords do not match.", 400)
        set_password(password)
    else:
        if time.time() < _failures["until"]:
            return _page("Too many wrong attempts. Wait 5 minutes.", 429)
        if not check_password(password):
            _failures["count"] += 1
            if _failures["count"] >= MAX_FAILURES:
                _failures.update(count=0, until=time.time() + LOCK_SECONDS)
            return _page("Wrong password.", 401)
    _failures.update(count=0, until=0.0)
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(COOKIE, new_token(), max_age=SESSION_HOURS * 3600, httponly=True, samesite="strict")
    return response


@router.post("/logout")
async def logout():
    end_all_sessions()
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE)
    return response
