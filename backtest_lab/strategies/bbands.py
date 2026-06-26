"""Bollinger Band mean-reversion — long, short, and bidirectional.

Bands are a 20-period SMA +/- 2 standard deviations.
  - LONG : enter when close crosses below the lower band, exit on cross above mid.
  - SHORT: enter when close crosses above the upper band, exit on cross below mid.
  - BIDIR: both, one position at a time (long takes precedence when flat).

Ported from experiments/bbands_{,short_,bidir_}session_backtest.py.
"""
import pandas as pd

from ..strategy import Signals, Strategy, register


def compute_bbands(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(period).mean()
    sd = close.rolling(period).std()
    return pd.DataFrame({"mid": mid, "upper": mid + std * sd, "lower": mid - std * sd})


def _crosses(df: pd.DataFrame, period: int, std: float):
    close = df["Close"]
    bb = compute_bbands(close, period, std)
    mid, upper, lower = bb["mid"], bb["upper"], bb["lower"]
    pc, pm, pu, pl = close.shift(1), mid.shift(1), upper.shift(1), lower.shift(1)
    return {
        "below_lower": ((close < lower) & (pc >= pl)).fillna(False),
        "above_upper": ((close > upper) & (pc <= pu)).fillna(False),
        "above_mid": ((close > mid) & (pc <= pm)).fillna(False),
        "below_mid": ((close < mid) & (pc >= pm)).fillna(False),
    }


@register
class BbandsLong(Strategy):
    name = "bbands_long"
    defaults = {"period": 20, "std": 2.0}

    def signals(self, df, params, session=None):
        c = _crosses(df, params["period"], params["std"])
        return Signals(c["below_lower"], c["above_mid"])


@register
class BbandsShort(Strategy):
    name = "bbands_short"
    defaults = {"period": 20, "std": 2.0}

    def signals(self, df, params, session=None):
        c = _crosses(df, params["period"], params["std"])
        false = pd.Series(False, index=df.index)
        return Signals(false, false, c["above_upper"], c["below_mid"])


@register
class BbandsBidir(Strategy):
    name = "bbands_bidir"
    defaults = {"period": 20, "std": 2.0}

    def signals(self, df, params, session=None):
        c = _crosses(df, params["period"], params["std"])
        return Signals(c["below_lower"], c["above_mid"], c["above_upper"], c["below_mid"])
