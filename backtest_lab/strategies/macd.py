"""MACD(12/26/9) signal-line crossover.

Long only:
  - ENTRY: MACD histogram (diff) crosses above zero (bullish cross)
  - EXIT:  MACD histogram crosses below zero (bearish cross)

Ported from experiments/macd_session_backtest.py.
"""
import pandas as pd

from ..strategy import Signals, Strategy, register


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_f = close.ewm(span=fast, adjust=False).mean()
    ema_s = close.ewm(span=slow, adjust=False).mean()
    macd = ema_f - ema_s
    sig = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "signal": sig, "diff": macd - sig})


@register
class Macd(Strategy):
    name = "macd"
    defaults = {"fast": 12, "slow": 26, "signal": 9}

    def signals(self, df, params, session=None):
        m = compute_macd(df["Close"], params["fast"], params["slow"], params["signal"])
        diff = m["diff"]
        prev = diff.shift(1)
        long_entry = ((diff > 0) & (prev <= 0)).fillna(False)
        long_exit = ((diff < 0) & (prev >= 0)).fillna(False)
        return Signals(long_entry, long_exit)
