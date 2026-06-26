"""Intraday strategies that need OHLCV + per-day resets.

These take a DataFrame slice (one session's worth of bars), not just close prices,
because VWAP needs volume and ORB needs intraday day-grouping.
"""
import pandas as pd
import vectorbt as vbt

FREQ = "5min"
INIT_CASH = 10_000
FEES = 0.0005


def _portfolio(close, entries, exits):
    return vbt.Portfolio.from_signals(
        close, entries, exits, freq=FREQ, init_cash=INIT_CASH, fees=FEES
    )


def vwap_fade(df: pd.DataFrame, z_threshold: float = 2.0) -> vbt.Portfolio:
    """Long when price is z_threshold std-devs below intraday VWAP; exit on revert."""
    close = df["Close"]
    volume = df["Volume"].replace(0, 1)  # avoid div-by-zero on illiquid bars
    day = pd.Series(close.index.date, index=close.index)

    pv = (close * volume).groupby(day).cumsum()
    cv = volume.groupby(day).cumsum()
    vwap = pv / cv

    diff = close - vwap
    rolling_std = diff.groupby(day).transform(lambda x: x.expanding().std())
    z = (diff / rolling_std).fillna(0)

    entries = z < -z_threshold
    exits = z >= 0
    return _portfolio(close, entries, exits)


def opening_range_breakout(df: pd.DataFrame, or_bars: int = 3) -> vbt.Portfolio:
    """Long when price breaks above the first `or_bars` bars' high; exit at end of day."""
    close = df["Close"]
    high = df["High"]
    day = pd.Series(close.index.date, index=close.index)

    or_high = high.groupby(day).transform(lambda x: x.iloc[:or_bars].max())
    bar_num = close.groupby(day).cumcount()
    last_bar = close.groupby(day).transform("count") - 1

    entries = (close > or_high) & (bar_num >= or_bars)
    exits = bar_num == last_bar
    return _portfolio(close, entries, exits)


def rsi2_connors(df: pd.DataFrame, rsi_period: int = 2, sma_period: int = 200,
                 lower: int = 10, upper: int = 70) -> vbt.Portfolio:
    """RSI(2) mean reversion, long-only, gated by SMA(200) trend filter."""
    close = df["Close"]
    rsi = vbt.RSI.run(close, window=rsi_period).rsi
    sma = vbt.MA.run(close, sma_period).ma

    entries = (rsi < lower) & (close > sma)
    exits = rsi > upper
    return _portfolio(close, entries, exits)
