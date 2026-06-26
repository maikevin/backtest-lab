"""Classic daily long/flat baselines (continuous mode — held across bars).

Reimplementations of the archived vectorbt baselines (experiments/strategies.py)
on the in-house engine. Not parity-checked against vectorbt (which is excluded);
validated functionally. Run on daily data via ``run_continuous``.
"""
import pandas as pd

from ..strategy import Signals, Strategy, register
from .bbands import compute_bbands
from .rsi_vwap import compute_rsi


@register
class SmaCross(Strategy):
    name = "sma_cross"
    mode = "continuous"
    defaults = {"fast": 50, "slow": 200}

    def signals(self, df, params, session=None):
        close = df["Close"]
        fast = close.rolling(params["fast"]).mean()
        slow = close.rolling(params["slow"]).mean()
        pf, ps = fast.shift(1), slow.shift(1)
        long_entry = ((fast > slow) & (pf <= ps)).fillna(False)
        long_exit = ((fast < slow) & (pf >= ps)).fillna(False)
        return Signals(long_entry, long_exit)


@register
class RsiMeanRev(Strategy):
    name = "rsi_meanrev"
    mode = "continuous"
    defaults = {"period": 14, "lower": 30, "upper": 70}

    def signals(self, df, params, session=None):
        rsi = compute_rsi(df["Close"], params["period"])
        prev = rsi.shift(1)
        long_entry = ((rsi < params["lower"]) & (prev >= params["lower"])).fillna(False)
        long_exit = ((rsi > params["upper"]) & (prev <= params["upper"])).fillna(False)
        return Signals(long_entry, long_exit)


@register
class BollingerBreakout(Strategy):
    name = "bb_breakout"
    mode = "continuous"
    defaults = {"period": 20, "std": 2.0}

    def signals(self, df, params, session=None):
        close = df["Close"]
        bb = compute_bbands(close, params["period"], params["std"])
        mid, upper = bb["mid"], bb["upper"]
        pc, pm, pu = close.shift(1), mid.shift(1), upper.shift(1)
        long_entry = ((close > upper) & (pc <= pu)).fillna(False)
        long_exit = ((close < mid) & (pc >= pm)).fillna(False)
        return Signals(long_entry, long_exit)


@register
class BuyHold(Strategy):
    name = "buy_hold"
    mode = "continuous"
    defaults = {}

    def signals(self, df, params, session=None):
        long_entry = pd.Series(False, index=df.index)
        if len(df):
            long_entry.iloc[0] = True
        return Signals(long_entry, pd.Series(False, index=df.index))
