from datetime import datetime, timedelta

from src.streaming.mcx_token_manager import COMMODITY_CONFIG, _find_near_month


def _contract(name, days, token):
    expiry = (datetime.now() + timedelta(days=days)).strftime("%d%b%Y").upper()
    return {"exch_seg": "MCX", "instrumenttype": "FUTCOM", "name": name,
            "symbol": f"{name}{expiry[:5]}{expiry[-2:]}FUT", "expiry": expiry, "token": token}


def test_aluminium_is_not_mistaken_for_a_mini_contract():
    # "ALUMINIUM" contains the letters MINI; the mini contract is named ALUMINI
    found = _find_near_month([_contract("ALUMINI", 10, "mini"), _contract("ALUMINIUM", 20, "main")],
                             "ALUMINIUM", COMMODITY_CONFIG["ALUMINIUM"])
    assert found and found["token"] == "main"


def test_aluminium_expiring_on_a_26th_is_found():
    # ...UM + 26 spells "M26", another old exclusion
    item = _contract("ALUMINIUM", 20, "main")
    item["symbol"] = "ALUMINIUM26FEB27FUT"
    assert _find_near_month([item], "ALUMINIUM", COMMODITY_CONFIG["ALUMINIUM"])
