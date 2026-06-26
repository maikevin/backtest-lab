"""Backtest engine: turn a strategy's signals into trades and metrics.

The engine owns everything generic so strategies stay tiny: it splits bars by
session, enforces the per-entry force-exit cutoff, applies fees and a simple
full-capital position size, extracts trades, and computes metrics next to a
buy & hold baseline.

Trade-loop precedence per bar mirrors the original session backtests:
  1. force-exit if the position has reached its cutoff (runs even out of session),
  2. otherwise, only inside the session: exit the current side on signal, then
     enter (long if long_entry, else short if short_entry).
Supports both long and short positions; short returns are inverted.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics
from .sessions import Session, in_session

TRADE_COLUMNS = ["session", "direction", "entry_time", "exit_time", "entry_price",
                 "exit_price", "pnl", "ret", "reason"]


@dataclass
class Result:
    trades: pd.DataFrame
    stats: dict
    bh: dict
    verdict: str
    by_session: dict


def _force_close_ts(entry_ts: pd.Timestamp, sess: Session) -> pd.Timestamp:
    """Timestamp at which an open position must be closed (per the original)."""
    force_min = sess.force_exit_min
    base = entry_ts.normalize()
    if sess.end_min >= 24 * 60:
        base = base + pd.Timedelta(days=1)
        force_min -= 24 * 60
    hh, mm = divmod(force_min, 60)
    return base.replace(hour=hh, minute=mm)


def _make_trade(sess, direction, entry_ts, exit_ts, entry_px, exit_px,
                fees, capital, reason):
    # signed gross return: long profits when price rises, short when it falls
    gross = (exit_px / entry_px - 1) if direction == "long" else (entry_px / exit_px - 1)
    shares = capital / entry_px
    fee_cost = fees * (entry_px + exit_px) * shares
    pnl = gross * capital - fee_cost
    return {
        "session": sess.name,
        "direction": direction,
        "entry_time": entry_ts.isoformat(),
        "exit_time": exit_ts.isoformat(),
        "entry_price": float(entry_px),
        "exit_price": float(exit_px),
        "pnl": float(pnl),
        "ret": float(pnl / capital),
        "reason": reason,
    }


def _as_bool_array(series, index):
    if series is None:
        return np.zeros(len(index), dtype=bool)
    return series.reindex(index, fill_value=False).to_numpy()


def _simulate(close: pd.Series, sig, sess: Session, fees: float, capital: float) -> list:
    index = close.index
    le = _as_bool_array(sig.long_entry, index)
    lx = _as_bool_array(sig.long_exit, index)
    se = _as_bool_array(sig.short_entry, index)
    sx = _as_bool_array(sig.short_exit, index)
    px_arr = close.to_numpy(dtype=float)

    trades = []
    pos = None  # None | "long" | "short"
    entry_px = 0.0
    entry_ts = None
    must_close_by = None

    def close_trade(exit_ts, exit_px, reason):
        nonlocal pos, entry_ts, must_close_by
        trades.append(_make_trade(sess, pos, entry_ts, exit_ts, entry_px, exit_px,
                                  fees, capital, reason))
        pos = None
        entry_ts = None
        must_close_by = None

    for i in range(len(index)):
        ts = index[i]
        px = px_arr[i]
        if np.isnan(px):
            continue

        # 1. force-exit runs regardless of session window
        if pos is not None and must_close_by is not None and ts >= must_close_by:
            close_trade(ts, px, "force_exit")
            continue

        if not in_session(ts, sess):
            continue

        # 2. exit the current side on signal
        if pos == "long" and lx[i]:
            close_trade(ts, px, "signal_exit")
            continue
        if pos == "short" and sx[i]:
            close_trade(ts, px, "signal_exit")
            continue

        # 3. enter (long takes precedence over short when flat)
        if pos is None:
            if le[i]:
                pos, entry_px, entry_ts = "long", px, ts
                must_close_by = _force_close_ts(ts, sess)
            elif se[i]:
                pos, entry_px, entry_ts = "short", px, ts
                must_close_by = _force_close_ts(ts, sess)

    # close any position still open at the last available bar
    if pos is not None:
        j = np.where(~np.isnan(px_arr))[0][-1]
        close_trade(index[j], px_arr[j], "eod")

    return trades


def run(strategy, df: pd.DataFrame, sessions, params=None, fees=0.0005,
        capital=10000) -> Result:
    """Backtest ``strategy`` over ``df`` across one or more ``sessions``."""
    params = {**getattr(strategy, "defaults", {}), **(params or {})}
    close = df["Close"]

    all_trades = []
    by_session = {}
    for sess in sessions:
        sig = strategy.signals(df, params, sess)
        trades = _simulate(close, sig, sess, fees, capital)
        by_session[sess.name] = trades
        all_trades.extend(trades)

    trades_df = pd.DataFrame(all_trades, columns=TRADE_COLUMNS)
    stats = metrics.trade_stats(trades_df)
    stats["total_ret"] = float(trades_df["ret"].sum()) if len(trades_df) else 0.0
    bh = metrics.buy_and_hold(df, capital)
    return Result(trades_df, stats, bh, metrics.verdict(stats["total_ret"], bh["ret"]),
                  by_session)


_CONTINUOUS = Session("all", 0, 24 * 60, 24 * 60 + 1, None)


def _simulate_continuous(close: pd.Series, sig, fees: float, capital: float) -> list:
    index = close.index
    le = _as_bool_array(sig.long_entry, index)
    lx = _as_bool_array(sig.long_exit, index)
    se = _as_bool_array(sig.short_entry, index)
    sx = _as_bool_array(sig.short_exit, index)
    px_arr = close.to_numpy(dtype=float)

    trades = []
    pos = None
    entry_px = 0.0
    entry_ts = None

    def close_trade(exit_ts, exit_px, reason):
        nonlocal pos, entry_ts
        trades.append(_make_trade(_CONTINUOUS, pos, entry_ts, exit_ts, entry_px,
                                  exit_px, fees, capital, reason))
        pos = None
        entry_ts = None

    for i in range(len(index)):
        ts = index[i]
        px = px_arr[i]
        if np.isnan(px):
            continue
        if pos == "long" and lx[i]:
            close_trade(ts, px, "signal_exit")
            continue
        if pos == "short" and sx[i]:
            close_trade(ts, px, "signal_exit")
            continue
        if pos is None:
            if le[i]:
                pos, entry_px, entry_ts = "long", px, ts
            elif se[i]:
                pos, entry_px, entry_ts = "short", px, ts

    if pos is not None:
        j = np.where(~np.isnan(px_arr))[0][-1]
        close_trade(index[j], px_arr[j], "eod")
    return trades


def run_continuous(strategy, df: pd.DataFrame, params=None, fees=0.0005,
                   capital=10000) -> Result:
    """Backtest a continuous (non-session) strategy: hold across bars, no force-exit."""
    params = {**getattr(strategy, "defaults", {}), **(params or {})}
    trades = _simulate_continuous(df["Close"], strategy.signals(df, params, None),
                                  fees, capital)
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    stats = metrics.trade_stats(trades_df)
    stats["total_ret"] = float(trades_df["ret"].sum()) if len(trades_df) else 0.0
    bh = metrics.buy_and_hold(df, capital)
    return Result(trades_df, stats, bh, metrics.verdict(stats["total_ret"], bh["ret"]),
                  {"all": trades})
