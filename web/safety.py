"""Make text from outside feeds and user notes harmless before a page renders it."""
import math
from urllib.parse import quote, urlsplit

from fastapi.responses import JSONResponse

# Look-alike characters: safe in HTML and in quoted attributes, and still readable
_SWAP = str.maketrans({"<": "‹", ">": "›", '"': "”", "'": "’", "`": "‘"})
_URL_KEYS = {"url", "link"}


def safe_url(value: str) -> str:
    if urlsplit(value).scheme.lower() not in ("http", "https"):
        return "#"
    return quote(value, safe=":/?#[]@!$&()*+,;=-._~%")


def clean(value, key: str = ""):
    if isinstance(value, str):
        return safe_url(value) if key in _URL_KEYS else value.translate(_SWAP)
    if isinstance(value, dict):
        return {clean(k): clean(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v, key) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(clean(content))
