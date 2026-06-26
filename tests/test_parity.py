"""Parity gate for every ported strategy.

For each strategy, load its archived original, compute the original's day-session
trades, run the refactored engine on the same bundled sample, and assert the
trade count and total return match. Recomputing the original at test time keeps
the refactor honest as long as experiments/ exists.
"""
import importlib.util
import os

import pandas as pd
import pytest

import backtest_lab
import backtest_lab.strategies  # noqa: F401  (registers all strategies)
from backtest_lab import engine
from backtest_lab.sessions import PRESETS
from backtest_lab.strategy import get

_PKG = os.path.dirname(backtest_lab.__file__)
SAMPLE = os.path.join(_PKG, "sample_data", "SPY_5m_sample.parquet")
EXP = os.path.join(_PKG, os.pardir, "experiments")


def _load(fname):
    spec = importlib.util.spec_from_file_location(
        "orig_" + fname.replace(".", "_"), os.path.join(EXP, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _original_day_trades(name, df):
    """Replicate the archived original's day-session trade list."""
    if name == "rsi_vwap":
        o = _load("rsi_vwap_session_backtest.py")
        cfg = o.SESSIONS["day"]
        return o.simulate_session(df, o.compute_rsi(df["Close"]),
                                  o.compute_session_vwap(df, cfg), cfg)
    files = {
        "bbands_long": "bbands_session_backtest.py",
        "bbands_short": "bbands_short_session_backtest.py",
        "bbands_bidir": "bbands_bidir_session_backtest.py",
        "vwap": "vwap_session_backtest.py",
        "supertrend": "supertrend_session_backtest.py",
        "macd": "macd_session_backtest.py",
    }
    o = _load(files[name])
    cfg = o.SESSIONS["day"]
    if name.startswith("bbands"):
        ind = o.compute_bbands(df["Close"])
    elif name == "vwap":
        ind = o.compute_session_vwap(df, cfg)
    elif name == "supertrend":
        ind = o.compute_supertrend(df)
    else:  # macd
        ind = o.compute_macd(df["Close"])
    return o.simulate_session(df, ind, cfg)


STRATEGIES = ["rsi_vwap", "bbands_long", "bbands_short", "bbands_bidir",
              "vwap", "supertrend", "macd"]


@pytest.mark.parametrize("name", STRATEGIES)
def test_strategy_parity_day_session(name):
    df = pd.read_parquet(SAMPLE)
    otrades = _original_day_trades(name, df)
    expected_n = len(otrades)
    expected_ret_pct = sum(t["ret_pct"] for t in otrades)

    r = engine.run(get(name)(), df, [PRESETS["day"]], fees=0.0)
    actual_ret_pct = r.stats["total_ret"] * 100

    assert r.stats["n_trades"] == expected_n
    assert abs(actual_ret_pct - expected_ret_pct) < 1e-6


def test_all_strategies_registered():
    from backtest_lab.strategy import names
    assert set(STRATEGIES).issubset(set(names()))
