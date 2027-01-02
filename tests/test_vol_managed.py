"""Exposure scaling uses only earlier days, never borrows, and pays for each change."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import vol_managed as vm


def curve(returns):
    return pd.Series(np.cumprod(1 + np.asarray(returns)), index=pd.date_range("2015-01-01", periods=len(returns), freq="B"))


def test_a_calm_account_is_left_alone():
    c = curve([0.001, -0.001] * 200)
    assert np.allclose(vm.managed(c, 0.01).pct_change().iloc[1:], c.pct_change().iloc[1:])


def test_a_wild_account_is_cut_and_falls_less():
    c = curve([0.04, -0.045] * 200)
    m = vm.managed(c, 0.0)
    assert (1 - m / m.cummax()).max() < 0.6 * (1 - c / c.cummax()).max()


def test_the_future_does_not_change_the_past():
    r = list(np.random.default_rng(1).normal(0, 0.02, 400))
    changed = r[:300] + [0.2, -0.2] * 50
    assert np.allclose(vm.managed(curve(r), 0.01).iloc[:300], vm.managed(curve(changed), 0.01).iloc[:300])


def test_passing_needs_every_condition():
    nifty = {"cagr": 12, "later": 12}
    good = {"cagr": 15, "worst_start": 13, "later": 14, "fall": 30}
    assert vm.passes(good, nifty)
    for bad in ({"fall": 36}, {"worst_start": 11}, {"later": 11}, {"cagr": 11}):
        assert not vm.passes({**good, **bad}, nifty)
