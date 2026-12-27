"""Numbers checked against independent calculations written here, not against the code under test."""
import datetime as dt
import random

import numpy as np
import pandas as pd
import pytest

from src.features import indicators as ind
from src.risk.costs import leg_charges
from src.risk.guard import check_order, max_quantity


def candles(n=600, seed=7):
    rng = np.random.default_rng(seed)
    close = pd.Series(500 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n))),
                      index=pd.date_range("2023-01-02", periods=n, freq="B", tz="UTC"))
    opn = close.shift().fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(opn, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(opn, close) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({"open": opn, "high": high, "low": low, "close": close,
                         "volume": rng.integers(1e5, 1e6, n).astype(float)})


# ── Charges ──────────────────────────────────────────────────────────────────
# NSE, Angel One. Rates checked 27 Dec 2026 on broker and secondary pages; confirm with a contract note.
def reference_charges(price, qty, side, product):
    value, buy = price * qty, side == "BUY"
    brokerage = 20 if product == "options" else min(20, max(5, value * 0.001))
    stt = value * {"delivery": 0.001, "intraday": 0 if buy else 0.00025,
                   "options": 0 if buy else 0.0015}[product]
    exchange = value * (0.0003553 if product == "options" else 0.0000307)
    sebi = value * 10 / 1e7
    stamp = value * (0.00015 if product == "delivery" else 0.00003) if buy else 0
    dp = 20 if product == "delivery" and not buy else 0
    return brokerage + stt + exchange + sebi + stamp + dp + 0.18 * (brokerage + exchange + sebi + dp)


@pytest.mark.severity("High")
@pytest.mark.parametrize("product", ["delivery", "intraday", "options"])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("price,qty", [(100, 1), (523.45, 37), (2500, 40)])
def test_charges(price, qty, side, product):
    """Brokerage, STT, exchange fee, SEBI fee, stamp duty, DP fee and GST match the published rates"""
    ours = leg_charges(price, qty, side, product)["total"]
    theirs = reference_charges(price, qty, side, product)
    assert ours == pytest.approx(theirs, abs=0.02), f"app Rs {ours}, reference Rs {theirs:.2f}"


# ── Indicators ───────────────────────────────────────────────────────────────
def recursive(values, alpha):
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1 - alpha) * out[-1])
    return np.array(out)


def test_moving_averages():
    """SMA, EMA and MACD match hand-written formulas"""
    close = candles().close
    np.testing.assert_allclose(ind.sma(close, 20).dropna(),
                               [close.values[i - 19:i + 1].mean() for i in range(19, len(close))])
    np.testing.assert_allclose(ind.ema(close, 20), recursive(close.values, 2 / 21))
    line = recursive(close.values, 2 / 13) - recursive(close.values, 2 / 27)
    np.testing.assert_allclose(ind.macd(close)["histogram"], line - recursive(line, 2 / 10), atol=1e-9)


def test_rsi():
    """RSI matches Wilder's method once warmed up"""
    close = candles().close
    step = np.diff(close.values)
    gain = recursive(np.clip(step, 0, None), 1 / 14)
    loss = recursive(np.clip(-step, 0, None), 1 / 14)
    np.testing.assert_allclose(ind.rsi(close).values[100:], (100 - 100 / (1 + gain / loss))[99:], atol=0.01)


@pytest.mark.severity("Medium")
def test_atr_matches_charting_platforms():
    """ATR matches Wilder's method, which TradingView and Angel One use by default"""
    df = candles()
    prev = df.close.shift()
    true_range = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1).max(axis=1)
    wilder = recursive(true_range.values, 1 / 14)
    gap = np.abs(ind.atr(df).values[100:] / wilder[100:] - 1)
    assert gap.max() < 0.01, (f"app ATR differs from Wilder ATR by {gap.mean():.1%} on average, "
                              f"{gap.max():.1%} at worst, so stops will not match your chart")


@pytest.mark.severity("Critical")
def test_no_look_ahead_in_features():
    """No indicator for a past day changes when later days are added"""
    from src.features.feature_engine import FeatureEngine
    df = candles()
    full = FeatureEngine("1d").build(df, drop_na=False)
    for cut in (250, 400, 550):
        part = FeatureEngine("1d").build(df.iloc[:cut], drop_na=False)
        numeric = part.select_dtypes("number").columns
        a, b = part[numeric].iloc[-30:], full[numeric].iloc[cut - 30:cut]
        bad = [c for c in numeric if not np.allclose(a[c], b[c], rtol=1e-6, atol=1e-6, equal_nan=True)]
        assert not bad, f"these use future data (cut at {cut}): {bad}"


# ── Backtest ─────────────────────────────────────────────────────────────────
def backtest(df):
    from src.backtesting.backtest_engine import BacktestEngine
    engine = BacktestEngine(initial_capital=100000, risk_per_trade=0.02, min_confidence=0.55)
    return engine.run("TEST", df.index[0].date(), df.index[-1].date(), df=df, verbose=False)


@pytest.fixture(scope="module")
def runs():
    return [(df, backtest(df)) for df in (candles(seed=s) for s in (1, 2, 3, 4, 5))]


@pytest.mark.severity("Critical")
def test_backtest_money_adds_up(runs):
    """Final capital equals starting capital plus the profit of every trade"""
    assert sum(len(r.trades) for _, r in runs) > 10, "too few trades to test anything"
    for _, r in runs:
        assert r.final_capital == pytest.approx(r.initial_capital + sum(t.net_pnl for t in r.trades), abs=1)
        for t in r.trades:
            expected = (reference_charges(t.entry_price, t.quantity, "BUY", "delivery")
                        + reference_charges(t.exit_price, t.quantity, "SELL", "delivery"))
            assert t.charges == pytest.approx(expected, abs=0.1), "a trade is missing costs"


@pytest.mark.severity("Critical")
def test_backtest_fills_are_possible(runs):
    """Buys fill at the next open plus slippage, and every price lies where the market traded"""
    for df, r in runs:
        days = [d.date() for d in df.index]
        for t in r.trades:
            entry, exit_ = df.iloc[days.index(t.entry_date)], df.iloc[days.index(t.exit_date)]
            assert t.entry_price == pytest.approx(entry.open * 1.0005, rel=1e-4)
            assert exit_.low * 0.999 <= t.exit_price <= exit_.high * 1.001


@pytest.mark.severity("Critical")
def test_backtest_has_no_look_ahead(runs):
    """Trades finished before a date are identical when the later data is removed"""
    df, full = runs[0]
    cut = 400
    part = backtest(df.iloc[:cut])
    before = df.index[cut - 5].date()
    key = lambda r: [(t.entry_date, t.exit_date, t.quantity, t.net_pnl) for t in r.trades if t.exit_date < before]
    assert key(part) == key(full)


# ── Risk limits ──────────────────────────────────────────────────────────────
@pytest.mark.severity("Critical")
def test_no_accepted_order_breaks_a_risk_rule():
    """20,000 random orders: nothing accepted can break risk per trade, positions, cash or averaging rules"""
    rng, accepted = random.Random(1), 0
    for _ in range(20000):
        capital = rng.choice([10000, 25000, 100000])
        price = rng.uniform(20, 3000)
        stop, qty = price * rng.uniform(0.7, 1.05), rng.randint(-1, 60)
        held = {f"S{i}": {"quantity": rng.randint(1, 5), "entry_price": 100.0, "stop_loss": 99.0}
                for i in range(rng.randint(0, 3))}
        if held and rng.random() < 0.3:
            held["S0"] = {"quantity": 2, "entry_price": price * rng.uniform(0.9, 1.1), "stop_loss": price * 0.9}
        symbol = rng.choice(["NEW", "S0"])
        cash, today = rng.uniform(0, capital), -rng.choice([0, capital * 0.01, capital * 0.03])
        ok, _ = check_order(side="BUY", qty=qty, price=price, stop_loss=stop, cash=cash, capital=capital,
                            positions=held, symbol=symbol, realized_today=today, max_risk_pct=0.02,
                            max_daily_loss_pct=0.02, max_positions=3, max_portfolio_risk=0.05)
        if not ok:
            continue
        accepted += 1
        assert qty > 0 and 0 < stop < price
        old = held.get(symbol, {"quantity": 0, "entry_price": 0})
        total = old["quantity"] + qty
        average = (old["quantity"] * old["entry_price"] + qty * price) / total
        assert (average - stop) * total <= capital * 0.02 + 0.01, "loss against cost is above the limit"
        assert price * qty <= cash
        assert today > -capital * 0.02
        assert symbol in held or len(held) < 3
        if symbol in held:
            assert price >= held[symbol]["entry_price"]
    assert accepted > 100, "the test generated almost no acceptable orders"


def test_position_size_is_the_largest_allowed():
    """Suggested quantity fits the limit and one more share would not"""
    for price, stop in [(500, 480), (100, 97), (2500, 2440)]:
        q = max_quantity(price, stop, 25000, 25000, 0.02)
        price *= 1.0005   # the fill includes slippage
        cost = lambda n: (price - stop) * n + reference_charges(price, n, "BUY", "delivery") \
            + reference_charges(stop, n, "SELL", "delivery")
        assert q == 0 or cost(q) <= 500.1
        assert cost(q + 1) > 500 - 0.1 or (q + 1) * price + 60 > 25000


@pytest.mark.severity("Critical")
def test_paper_account_reconciles(tmp_path, monkeypatch):
    """After 200 random buys and sells, cash, positions and profit agree to the paisa"""
    from qa.test_2_storage import order
    from src.execution.paper_broker import PaperBroker
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "p.json")
    monkeypatch.setattr("src.execution.paper_broker.entry_block", lambda *a, **k: None)   # tested below
    broker, rng = PaperBroker(initial_capital=1e6), random.Random(3)
    for _ in range(200):
        symbol = rng.choice(["SBIN", "ITC", "TCS"])
        held = broker.portfolio.positions.get(symbol, {}).get("quantity", 0)
        side = "SELL" if held and rng.random() < 0.5 else "BUY"
        qty = rng.randint(1, held) if side == "SELL" else rng.randint(1, 20)
        price = rng.uniform(100, 900)
        broker.execute(order(side, qty, price, symbol), current_price=price)
    p = broker.portfolio
    cash = 1e6 + sum(t["net_cost"] * (1 if t["side"] == "SELL" else -1) for t in p.trade_log)
    assert p.cash == pytest.approx(cash, abs=1)
    invested = sum(x["quantity"] * x["entry_price"] + x["entry_charges"] for x in p.positions.values())
    realised = sum(t["pnl"] for t in p.closed_trades)
    assert p.cash + invested == pytest.approx(1e6 + realised, abs=2)


@pytest.mark.severity("Critical")
def test_losses_block_new_buys_but_never_exits(tmp_path, monkeypatch):
    """After a loss the same share cannot be bought again at once, and selling is never blocked"""
    from qa.test_2_storage import order
    from src.execution.paper_broker import PaperBroker
    monkeypatch.setattr(PaperBroker, "LOG_PATH", tmp_path / "p.json")
    broker = PaperBroker(initial_capital=100000)
    broker.execute(order("BUY", 10, 500), current_price=500)
    broker.execute(order("BUY", 2, 100, "ITC"), current_price=100)
    broker.execute(order("SELL", 10, 450), current_price=450)
    with pytest.raises(ValueError, match="Cooldown"):
        broker.execute(order("BUY", 10, 450), current_price=450)
    broker.execute(order("SELL", 2, 90, "ITC"), current_price=90)
    assert "ITC" not in broker.portfolio.positions, "an exit was blocked"


@pytest.mark.severity("High")
def test_every_script_and_module_imports():
    """Every Python file in src and scripts loads, and every .ps1 points at a script that exists"""
    import importlib.util
    import re
    import subprocess
    import sys
    from qa.sandbox import PROJECT
    missing = [f"{ps.name} -> {name}" for ps in (PROJECT / "win").glob("*.ps1")
               for name in re.findall(r"scripts[\\/](\w+\.py)", ps.read_text(encoding="utf-8-sig"))
               if not (PROJECT / "scripts" / name).exists()]
    assert not missing, missing
    code = ("import importlib, pathlib, sys\n"
            "sys.path.insert(0, 'scripts'); bad = []\n"
            "for p in [*pathlib.Path('src').rglob('*.py'), *pathlib.Path('scripts').glob('*.py')]:\n"
            "    name = p.stem if p.parts[0] == 'scripts' else '.'.join(p.with_suffix('').parts)\n"
            "    try:\n"
            "        if p.stem.startswith('astro_') and p.parts[0] == 'scripts':  # these run when loaded\n"
            "            compile(p.read_text(encoding='utf-8-sig'), str(p), 'exec')\n"
            "        else: importlib.import_module(name)\n"
            "    except Exception as e: bad.append(f'{p.as_posix()}: {type(e).__name__}: {e}'[:150])\n"
            "print('\\n'.join(bad)); sys.exit(bool(bad))")
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stdout or done.stderr[-600:]


# ── Calendar, currency, options ──────────────────────────────────────────────
@pytest.mark.severity("High")
@pytest.mark.parametrize("when,open_", [("2026-12-24 09:14", False), ("2026-12-24 09:15", True),
                                        ("2026-12-24 15:29", True), ("2026-12-24 15:30", False),
                                        ("2026-12-25 11:00", False), ("2026-12-26 11:00", False),
                                        ("2027-01-26 11:00", False), ("2027-01-27 11:00", True)])
def test_market_hours(when, open_):
    """NSE is open only in trading hours on trading days"""
    from src.utils.market_hours import IST, market_hours
    moment = dt.datetime.fromisoformat(when).replace(tzinfo=IST)
    assert market_hours.is_nse_tradeable(moment) is open_


def test_monthly_expiry_is_a_trading_day():
    """Every 2026 and 2027 monthly expiry is a weekday that is not a holiday"""
    from src.utils.market_hours import NSE_HOLIDAYS, monthly_expiry
    for year in (2026, 2027):
        for month in range(1, 13):
            for exchange in ("NSE", "BSE"):
                day = monthly_expiry(year, month, exchange)
                assert day.month == month and day.weekday() < 5 and day not in NSE_HOLIDAYS


def test_unit_conversion():
    """Dollar quotes are converted once; rupee quotes (NSE, MCX) are left alone"""
    from src.streaming.price_store import convert_price
    assert convert_price("BTC", 60000, 90) == pytest.approx(5_400_000)
    for symbol in ("SBIN", "GOLD", "SILVER", "CRUDEOIL"):
        assert convert_price(symbol, 800, 90) == 800


@pytest.mark.severity("Medium")
def test_pcr_and_max_pain():
    """Put-call ratio and max pain match a direct calculation"""
    from src.analysis.options_oi import OptionsChain, StrikeData
    rng = random.Random(5)
    strikes = []
    for k in range(23000, 25001, 100):
        fields = dict.fromkeys(StrikeData.__dataclass_fields__, 0)
        fields.update(strike=k, call_oi=rng.randint(1, 9999), put_oi=rng.randint(1, 9999), is_atm=False)
        strikes.append(StrikeData(**fields))
    chain = OptionsChain("NIFTY", "x", 24000, 24000, strikes)
    pain = {t.strike: sum(s.call_oi * max(0, t.strike - s.strike) + s.put_oi * max(0, s.strike - t.strike)
                          for s in strikes) for t in strikes}
    assert chain.pcr == round(sum(s.put_oi for s in strikes) / sum(s.call_oi for s in strikes), 3)
    right = min(pain, key=pain.get)
    assert chain.max_pain_simple == right, (
        f"max pain shown on the Options page is {chain.max_pain_simple}, correct value is {right} "
        "(call and put payouts are swapped)")


@pytest.mark.severity("Low")
def test_option_engine_methods_exist():
    """Every option-chain method the F&O engine calls is defined"""
    import inspect
    import re
    from src.fotrading import fo_engine, option_chain
    called = set(re.findall(r"\bchain\.(get_\w+)\(", inspect.getsource(fo_engine)))
    classes = [c for c in vars(option_chain).values() if isinstance(c, type)]
    missing = sorted(m for m in called if not any(hasattr(c, m) for c in classes))
    assert not missing, f"called but never defined, so option ideas crash: {missing}"
