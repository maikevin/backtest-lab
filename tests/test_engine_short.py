import pandas as pd

from backtest_lab.engine import run
from backtest_lab.sessions import Session
from backtest_lab.strategy import Signals, Strategy

DAY = Session("day", 6 * 60, 13 * 60, 13 * 60 + 10)


def _df(closes, start="2026-06-01 06:00"):
    idx = pd.date_range(start, periods=len(closes), freq="5min",
                        tz="America/Los_Angeles")
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": [1] * len(closes)},
        index=idx,
    )


class _ShortAt(Strategy):
    name = "_short"
    defaults = {}

    def __init__(self, entry_at, exit_at):
        self.entry_at, self.exit_at = entry_at, exit_at

    def signals(self, df, params, session=None):
        false = pd.Series(False, index=df.index)
        se = pd.Series([i in self.entry_at for i in range(len(df))], index=df.index)
        sx = pd.Series([i in self.exit_at for i in range(len(df))], index=df.index)
        return Signals(false, false, se, sx)


def test_short_profits_when_price_falls():
    df = _df([14, 13, 12, 11, 10])               # short bar 0 @14, cover bar 2 @12
    r = run(_ShortAt({0}, {2}), df, [DAY], fees=0.0)
    assert r.stats["n_trades"] == 1
    t = r.trades.iloc[0]
    assert t.direction == "short"
    assert abs(t.entry_price - 14) < 1e-9
    assert abs(t.exit_price - 12) < 1e-9
    assert t.ret > 0                              # entry/exit - 1 = 14/12 - 1 > 0


def test_short_loses_when_price_rises():
    df = _df([10, 11, 12, 13, 14])
    r = run(_ShortAt({0}, {2}), df, [DAY], fees=0.0)
    assert r.trades.iloc[0].direction == "short"
    assert r.trades.iloc[0].ret < 0              # 10/12 - 1 < 0


def test_short_signed_return_matches_formula():
    df = _df([20, 18, 16, 14, 12])               # short @20, cover @16
    r = run(_ShortAt({0}, {2}), df, [DAY], fees=0.0)
    assert abs(r.trades.iloc[0].ret - (20 / 16 - 1)) < 1e-9
