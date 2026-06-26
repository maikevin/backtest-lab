import numpy as np
import pandas as pd

import backtest_lab.strategies  # noqa: F401  (registers all strategies)
from backtest_lab.engine import run_continuous
from backtest_lab.strategy import Signals, get, names

FOUNDATIONS = ["sma_cross", "rsi_meanrev", "bb_breakout", "buy_hold"]


def _daily(closes, start="2020-01-01"):
    idx = pd.date_range(start, periods=len(closes), freq="1D", tz="UTC")
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": [1000] * len(closes)},
        index=idx,
    )


def test_foundations_registered_and_continuous():
    for n in FOUNDATIONS:
        assert n in names()
        assert get(n).mode == "continuous"


def test_foundations_signals_well_formed():
    # a noisy uptrend long enough for SMA(50/200)... use shorter params via run
    closes = list(100 + np.cumsum(np.sin(np.arange(300) / 7) + 0.1))
    df = _daily(closes)
    for n in FOUNDATIONS:
        sig = get(n)().signals(df, get(n).defaults)
        assert isinstance(sig, Signals)
        assert len(sig.long_entry) == len(df)
        assert sig.long_entry.dtype == bool


def test_buy_hold_runs_to_end():
    df = _daily([100, 120, 90, 140, 130])
    r = run_continuous(get("buy_hold")(), df, fees=0.0)
    assert r.stats["n_trades"] == 1
    assert abs(r.trades.iloc[0].exit_price - 130) < 1e-9


def test_sma_cross_smoke_produces_trades():
    # fast crosses slow up then down -> at least one completed trade
    closes = list(np.r_[np.full(30, 100.0), np.linspace(100, 140, 40),
                        np.linspace(140, 100, 40)])
    df = _daily(closes)
    r = run_continuous(get("sma_cross")(), df, params={"fast": 5, "slow": 20}, fees=0.0)
    assert r.stats["n_trades"] >= 1
