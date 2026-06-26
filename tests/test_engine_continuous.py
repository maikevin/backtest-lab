import pandas as pd

from backtest_lab.engine import run_continuous
from backtest_lab.strategy import Signals, Strategy


def _daily(closes, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(closes), freq="1D", tz="UTC")
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": [1] * len(closes)},
        index=idx,
    )


class _FixedSignals(Strategy):
    name = "_fixed"
    mode = "continuous"

    def __init__(self, entry_at, exit_at):
        self.entry_at, self.exit_at = entry_at, exit_at

    def signals(self, df, params, session=None):
        le = pd.Series([i in self.entry_at for i in range(len(df))], index=df.index)
        lx = pd.Series([i in self.exit_at for i in range(len(df))], index=df.index)
        return Signals(le, lx)


class _BuyHold(Strategy):
    name = "_bh"
    mode = "continuous"

    def signals(self, df, params, session=None):
        le = pd.Series(False, index=df.index)
        le.iloc[0] = True
        return Signals(le, pd.Series(False, index=df.index))


def test_continuous_holds_across_bars():
    # entry day 1, exit day 8 — position held across many "days", no force-exit
    df = _daily([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
    r = run_continuous(_FixedSignals({1}, {8}), df, fees=0.0)
    assert r.stats["n_trades"] == 1
    t = r.trades.iloc[0]
    assert abs(t.entry_price - 101) < 1e-9
    assert abs(t.exit_price - 108) < 1e-9


def test_continuous_buy_hold_one_trade_to_end():
    df = _daily([100, 110, 90, 120, 130])
    r = run_continuous(_BuyHold(), df, fees=0.0)
    assert r.stats["n_trades"] == 1
    t = r.trades.iloc[0]
    assert abs(t.entry_price - 100) < 1e-9
    assert abs(t.exit_price - 130) < 1e-9      # closed at the last bar
    assert t.reason == "eod"
    # with no fees, a single buy & hold trade matches the baseline return
    assert abs(r.stats["total_ret"] - r.bh["ret"]) < 1e-9
