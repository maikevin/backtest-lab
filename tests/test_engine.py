import pandas as pd

from backtest_lab.engine import run
from backtest_lab.sessions import Session
from backtest_lab.strategy import Signals, Strategy


def _df(closes, start="2026-06-01 06:00"):
    idx = pd.date_range(start, periods=len(closes), freq="5min",
                        tz="America/Los_Angeles")
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": [1] * len(closes)},
        index=idx,
    )


class _FixedSignals(Strategy):
    """Entry/exit at fixed bar positions, for deterministic engine tests."""
    name = "_fixed"
    defaults = {}

    def __init__(self, entry_at, exit_at):
        self.entry_at, self.exit_at = entry_at, exit_at

    def signals(self, df, params, session=None):
        le = pd.Series([i in self.entry_at for i in range(len(df))], index=df.index)
        lx = pd.Series([i in self.exit_at for i in range(len(df))], index=df.index)
        return Signals(le, lx)


DAY = Session("day", 6 * 60, 13 * 60, 13 * 60 + 10)


def test_engine_single_trade_exit_on_signal():
    df = _df([10, 11, 12, 13, 14])              # entry bar 0, exit bar 2
    r = run(_FixedSignals({0}, {2}), df, [DAY], fees=0.0)
    assert r.stats["n_trades"] == 1
    t = r.trades.iloc[0]
    assert abs(t.entry_price - 10) < 1e-9
    assert abs(t.exit_price - 12) < 1e-9
    assert abs(t.ret - (12 / 10 - 1)) < 1e-9     # ret == exit/entry - 1 when fees=0


def test_engine_force_exit_closes_position():
    # entry at bar 0; never signals an exit; force-exit at 13:10 should close it.
    # build bars from 12:55 into past 13:10 so a bar crosses the cutoff.
    df = _df([10, 11, 12, 13], start="2026-06-01 12:55")  # 12:55,13:00,13:05,13:10
    r = run(_FixedSignals({0}, set()), df, [DAY], fees=0.0)
    assert r.stats["n_trades"] == 1
    # entry at 12:55 (in session); force-exit fires at the 13:10 bar
    assert r.trades.iloc[0].reason == "force_exit"


def test_engine_fees_reduce_pnl():
    df = _df([10, 11, 12, 13, 14])
    r_nofee = run(_FixedSignals({0}, {2}), df, [DAY], fees=0.0, capital=10000)
    r_fee = run(_FixedSignals({0}, {2}), df, [DAY], fees=0.001, capital=10000)
    assert r_fee.trades.iloc[0].pnl < r_nofee.trades.iloc[0].pnl


def test_engine_verdict_present():
    df = _df([10, 11, 12, 13, 14])
    r = run(_FixedSignals({0}, {2}), df, [DAY], fees=0.0)
    assert r.verdict in ("Beats", "Lags")
