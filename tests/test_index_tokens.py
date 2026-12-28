"""Angel One index codes. A wrong one shows another index's price under this name."""
import pytest

from src.data.adapters.angel_one_adapter import ANGEL_TOKENS
from src.streaming.angel_one_ticker import NSE_TOKENS

# From Angel One's SmartAPI forum, "Sectoral token and symbols" (topic 5402), checked 28 Dec 2026
INDEX_CODES = {"NIFTYIT": "99926008", "BANKNIFTY": "99926009", "FINNIFTY": "99926037"}


@pytest.mark.parametrize("symbol,code", INDEX_CODES.items())
def test_index_codes(symbol, code):
    assert NSE_TOKENS[symbol] == ("NSE", code) and ANGEL_TOKENS[symbol] == ("NSE", code)


def test_feed_and_history_use_the_same_codes():
    assert {s: t for s, t in NSE_TOKENS.items() if ANGEL_TOKENS.get(s) != t} == {}
