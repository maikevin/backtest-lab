"""Supertrend (ATR-banded trend follower).

Long only:
  - ENTRY: trend flips up (direction -1 -> 1)
  - EXIT:  trend flips down (direction 1 -> -1)

compute_supertrend is ported verbatim from
experiments/supertrend_session_backtest.py (Wilder ATR + final-band loop).
"""
import numpy as np
import pandas as pd

from ..strategy import Signals, Strategy, register


def compute_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """Standard Supertrend. Columns: atr, line, direction (1=up, -1=down)."""
    high = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    close = df["Close"].to_numpy()

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
    atr = np.zeros_like(close)
    atr[:period] = np.nan
    if len(close) >= period:
        atr[period - 1] = np.nanmean(tr[:period])
        for i in range(period, len(close)):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2
    basic_upper = hl2 + mult * atr
    basic_lower = hl2 - mult * atr

    final_upper = np.zeros_like(close)
    final_lower = np.zeros_like(close)
    supertrend = np.full_like(close, np.nan, dtype=float)
    direction = np.zeros_like(close, dtype=int)

    for i in range(len(close)):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(final_upper[i - 1]) or final_upper[i - 1] == 0:
            final_upper[i] = basic_upper[i]
            final_lower[i] = basic_lower[i]
            supertrend[i] = final_upper[i]
            direction[i] = -1
            continue

        final_upper[i] = basic_upper[i] if (basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]) else final_upper[i - 1]
        final_lower[i] = basic_lower[i] if (basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]) else final_lower[i - 1]

        if supertrend[i - 1] == final_upper[i - 1]:
            if close[i] > final_upper[i]:
                supertrend[i] = final_lower[i]
                direction[i] = 1
            else:
                supertrend[i] = final_upper[i]
                direction[i] = -1
        else:
            if close[i] < final_lower[i]:
                supertrend[i] = final_upper[i]
                direction[i] = -1
            else:
                supertrend[i] = final_lower[i]
                direction[i] = 1

    return pd.DataFrame({"atr": atr, "line": supertrend, "direction": direction}, index=df.index)


@register
class Supertrend(Strategy):
    name = "supertrend"
    defaults = {"atr_period": 10, "mult": 3.0}

    def signals(self, df, params, session=None):
        st = compute_supertrend(df, params["atr_period"], params["mult"])
        direction = st["direction"]
        prev = direction.shift(1)
        flip_up = ((direction == 1) & (prev == -1)).fillna(False)
        flip_down = ((direction == -1) & (prev == 1)).fillna(False)
        return Signals(flip_up, flip_down)
