"""VWAP crossover — "trade with the session's bid".

Long only:
  - ENTRY: close crosses above the session VWAP (bullish confirmation)
  - EXIT:  close crosses below the session VWAP (lost the bid)

Ported from experiments/vwap_session_backtest.py.
"""
from ..strategy import Signals, Strategy, register
from .rsi_vwap import session_vwap


@register
class Vwap(Strategy):
    name = "vwap"
    defaults = {}

    def signals(self, df, params, session=None):
        close = df["Close"]
        vwap = session_vwap(df, session)
        pc, pv = close.shift(1), vwap.shift(1)
        long_entry = ((close > vwap) & (pc <= pv)).fillna(False)
        long_exit = ((close < vwap) & (pc >= pv)).fillna(False)
        return Signals(long_entry, long_exit)
