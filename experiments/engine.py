"""Minimal pandas-only long-flat backtest engine.

Replaces vectorbt for daily strategies — no numba/build dependencies.
"""
import numpy as np
import pandas as pd

INIT_CASH = 10_000.0
FEES = 0.0005  # 5 bps round trip absorbed at entry+exit


def _equity_curve(price: pd.Series, position: pd.Series) -> pd.Series:
    """position: 0 or 1 series indexed like price (held during the bar)."""
    rets = price.pct_change().fillna(0)
    strat_rets = rets * position.shift(1).fillna(0)
    # apply fees on position changes
    trades = position.diff().abs().fillna(0)
    strat_rets = strat_rets - trades * FEES
    equity = (1 + strat_rets).cumprod() * INIT_CASH
    return equity


def _trade_stats(position: pd.Series, price: pd.Series) -> tuple[int, float]:
    """Return (n_trades, win_rate_pct). A trade = entry to next exit."""
    pos = position.values
    p = price.values
    n_trades = 0
    wins = 0
    entry_price = None
    for i in range(len(pos)):
        if pos[i] == 1 and (i == 0 or pos[i - 1] == 0):
            entry_price = p[i]
        elif pos[i] == 0 and i > 0 and pos[i - 1] == 1 and entry_price is not None:
            n_trades += 1
            if p[i] > entry_price:
                wins += 1
            entry_price = None
    win_rate = (wins / n_trades * 100) if n_trades else 0.0
    return n_trades, win_rate


def backtest(price: pd.Series, position: pd.Series, periods_per_year: int = 252) -> dict:
    equity = _equity_curve(price, position)
    rets = equity.pct_change().dropna()
    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100

    if len(rets) < 2 or rets.std() == 0:
        sharpe = 0.0
    else:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(periods_per_year))

    running_max = equity.cummax()
    drawdown = (equity / running_max - 1)
    max_dd = float(drawdown.min() * 100)

    n_trades, win_rate = _trade_stats(position, price)

    return {
        "total_return_pct": float(total_return),
        "sharpe": sharpe,
        "max_dd_pct": max_dd,
        "win_rate_pct": win_rate,
        "trades": n_trades,
        "equity": equity,
    }


# ---------- daily strategies as position series ----------

def pos_buy_hold(price: pd.Series) -> pd.Series:
    p = pd.Series(0, index=price.index)
    p.iloc[1:] = 1
    return p


def pos_sma_crossover(price: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ma = price.rolling(fast).mean()
    slow_ma = price.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(int)


def _rsi(price: pd.Series, period: int) -> pd.Series:
    delta = price.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_dn = dn.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_dn.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def pos_rsi_mean_reversion(price: pd.Series, period: int = 14, lower: int = 30, upper: int = 70) -> pd.Series:
    rsi = _rsi(price, period)
    pos = pd.Series(0, index=price.index)
    holding = 0
    for i in range(len(price)):
        if holding == 0 and rsi.iloc[i] < lower:
            holding = 1
        elif holding == 1 and rsi.iloc[i] > upper:
            holding = 0
        pos.iloc[i] = holding
    return pos


def pos_bollinger(price: pd.Series, window: int = 20, std: float = 2.0) -> pd.Series:
    mid = price.rolling(window).mean()
    sd = price.rolling(window).std()
    upper = mid + std * sd
    pos = pd.Series(0, index=price.index)
    holding = 0
    for i in range(len(price)):
        if holding == 0 and price.iloc[i] > upper.iloc[i]:
            holding = 1
        elif holding == 1 and price.iloc[i] < mid.iloc[i]:
            holding = 0
        pos.iloc[i] = holding
    return pos


def pos_rsi2_connors(price: pd.Series, rsi_period: int = 2, sma_period: int = 200,
                     lower: int = 10, upper: int = 70) -> pd.Series:
    rsi = _rsi(price, rsi_period)
    sma = price.rolling(sma_period).mean()
    pos = pd.Series(0, index=price.index)
    holding = 0
    for i in range(len(price)):
        if holding == 0 and rsi.iloc[i] < lower and price.iloc[i] > (sma.iloc[i] or 0):
            holding = 1
        elif holding == 1 and rsi.iloc[i] > upper:
            holding = 0
        pos.iloc[i] = holding
    return pos
