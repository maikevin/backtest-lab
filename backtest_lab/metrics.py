"""Performance metrics for a set of trades, plus a buy & hold baseline.

The honesty layer: every strategy result is reported next to what simply
holding the instrument over the same period would have returned.

A trades DataFrame has columns: ``entry_price``, ``exit_price``, ``pnl``,
``ret`` (one row per closed trade).
"""
import numpy as np
import pandas as pd


def trade_stats(trades: pd.DataFrame) -> dict:
    """Summary statistics for a set of closed trades."""
    n = len(trades)
    if n == 0:
        return {"n_trades": 0, "win_rate": 0.0, "total_pnl": 0.0,
                "avg_ret": 0.0, "max_drawdown": 0.0, "sharpe": 0.0}

    pnl = trades["pnl"].to_numpy(dtype=float)
    ret = trades["ret"].to_numpy(dtype=float)

    equity = np.cumsum(pnl)
    running_max = np.maximum.accumulate(equity)
    max_drawdown = float(np.max(running_max - equity))

    std = ret.std(ddof=1) if n > 1 else 0.0
    sharpe = float(ret.mean() / std) if std > 0 else 0.0

    return {
        "n_trades": int(n),
        "win_rate": float((pnl > 0).mean()),
        "total_pnl": float(pnl.sum()),
        "avg_ret": float(ret.mean()),
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
    }


def buy_and_hold(df: pd.DataFrame, capital: float) -> dict:
    """Return of holding the instrument from first to last close."""
    first = float(df["Close"].iloc[0])
    last = float(df["Close"].iloc[-1])
    ret = last / first - 1.0
    return {"ret": ret, "pnl": capital * ret}


def verdict(strategy_ret: float, bh_ret: float) -> str:
    """Did the strategy beat simply holding?"""
    return "Beats" if strategy_ret > bh_ret else "Lags"
