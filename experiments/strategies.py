"""Three baseline long/flat strategies built on vectorbt."""
import vectorbt as vbt
import pandas as pd


def sma_crossover(price: pd.Series, fast: int = 50, slow: int = 200) -> vbt.Portfolio:
    fast_ma = vbt.MA.run(price, fast)
    slow_ma = vbt.MA.run(price, slow)
    entries = fast_ma.ma_crossed_above(slow_ma)
    exits = fast_ma.ma_crossed_below(slow_ma)
    return vbt.Portfolio.from_signals(price, entries, exits, freq="1D", init_cash=10_000, fees=0.0005)


def rsi_mean_reversion(price: pd.Series, period: int = 14, lower: int = 30, upper: int = 70) -> vbt.Portfolio:
    rsi = vbt.RSI.run(price, window=period)
    entries = rsi.rsi_crossed_below(lower)
    exits = rsi.rsi_crossed_above(upper)
    return vbt.Portfolio.from_signals(price, entries, exits, freq="1D", init_cash=10_000, fees=0.0005)


def bollinger_breakout(price: pd.Series, window: int = 20, std: float = 2.0) -> vbt.Portfolio:
    bb = vbt.BBANDS.run(price, window=window, alpha=std)
    entries = price.vbt.crossed_above(bb.upper)
    exits = price.vbt.crossed_below(bb.middle)
    return vbt.Portfolio.from_signals(price, entries, exits, freq="1D", init_cash=10_000, fees=0.0005)


def buy_and_hold(price: pd.Series) -> vbt.Portfolio:
    entries = pd.Series(False, index=price.index)
    entries.iloc[0] = True
    exits = pd.Series(False, index=price.index)
    return vbt.Portfolio.from_signals(price, entries, exits, freq="1D", init_cash=10_000)
