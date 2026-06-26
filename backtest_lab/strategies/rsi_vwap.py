"""RSI(14) + VWAP confluence — "buy the pullback in a VWAP-confirmed uptrend".

Long only:
  - ENTRY: RSI crosses above ``oversold`` (recovery) AND close > session VWAP
  - EXIT:  RSI crosses above ``exit_level`` (target) OR close < session VWAP (stop)

VWAP is reset per calendar day and computed only on in-session bars, so the
strategy needs the session passed by the engine. Ported faithfully from
experiments/rsi_vwap_session_backtest.py.
"""
import numpy as np
import pandas as pd

from ..sessions import in_session
from ..strategy import Signals, Strategy, register


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (EWM with alpha=1/period), neutral 50 where undefined."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def session_vwap(df: pd.DataFrame, session=None) -> pd.Series:
    """Per-day VWAP over in-session bars; NaN outside the session window."""
    if session is None:
        mask = np.ones(len(df), dtype=bool)
    else:
        mask = np.array([in_session(ts, session) for ts in df.index])
    sub = df[mask]
    out = pd.Series(index=df.index, dtype=float)
    if sub.empty:
        return out
    tpv = (sub["High"] + sub["Low"] + sub["Close"]) / 3
    pv = tpv * sub["Volume"]
    day = sub.index.date
    cum_pv = pv.groupby(day).cumsum()
    cum_vol = sub["Volume"].groupby(day).cumsum()
    vwap_sub = cum_pv / cum_vol.replace(0, np.nan)
    out.loc[vwap_sub.index] = vwap_sub.to_numpy()
    return out


@register
class RsiVwap(Strategy):
    name = "rsi_vwap"
    defaults = {"rsi_period": 14, "oversold": 30, "exit_level": 50}

    def signals(self, df: pd.DataFrame, params: dict, session=None) -> Signals:
        close = df["Close"]
        rsi = compute_rsi(close, params["rsi_period"])
        vwap = session_vwap(df, session)
        prev = rsi.shift(1)

        cross_oversold = (rsi > params["oversold"]) & (prev <= params["oversold"])
        cross_exit = (rsi > params["exit_level"]) & (prev <= params["exit_level"])

        long_entry = (cross_oversold & (close > vwap)).fillna(False)
        long_exit = (cross_exit | (close < vwap)).fillna(False)
        return Signals(long_entry, long_exit)
