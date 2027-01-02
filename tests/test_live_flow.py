from src.analytics import live_flow


def quote(price, volume):
    return {"tradingSymbol": "AAA-EQ", "ltp": price, "tradeVolume": volume, "avgPrice": price, "percentChange": 1}


def test_flow_takes_the_direction_of_the_price():
    state = {}
    live_flow.add_quotes(state, [quote(100, 1000)], 0)
    assert state["AAA"]["flow"] == 0                       # nothing to compare with yet
    live_flow.add_quotes(state, [quote(101, 1500)], 15)
    assert state["AAA"]["flow"] == 500 * 101
    live_flow.add_quotes(state, [quote(99, 1700)], 30)
    assert state["AAA"]["flow"] == 500 * 101 - 200 * 99


def test_volume_missed_in_a_long_gap_gets_no_direction():
    state = {}
    live_flow.add_quotes(state, [quote(100, 1000)], 0)
    live_flow.add_quotes(state, [quote(120, 9000)], 1000)
    assert state["AAA"]["flow"] == 0
    assert live_flow.summary(state, {})["sectors"][0]["sector"] == "Unclassified"
