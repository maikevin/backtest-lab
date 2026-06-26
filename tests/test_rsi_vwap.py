import numpy as np
import pandas as pd

from backtest_lab.sessions import Session
from backtest_lab.strategy import Signals, get
from backtest_lab.strategies.rsi_vwap import compute_rsi, session_vwap

DAY = Session("day", 6 * 60, 13 * 60, 13 * 60 + 10, "SPY")


def _day_df(closes, vols=None, start="2026-06-01 06:00"):
    idx = pd.date_range(start, periods=len(closes), freq="5min",
                        tz="America/Los_Angeles")
    vols = vols if vols is not None else [100] * len(closes)
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes,
         "Close": closes, "Volume": vols},
        index=idx,
    )


def test_compute_rsi_all_gains_is_neutral_50():
    # Quirk inherited from the original: with zero losses avg_loss=0 -> rs=NaN
    # -> RSI undefined -> filled with neutral 50. Documented, not a bug.
    s = pd.Series(np.arange(1, 60, dtype=float))
    rsi = compute_rsi(s, period=14)
    assert rsi.iloc[-1] == 50.0


def test_compute_rsi_strong_uptrend_is_high():
    # mostly +3 gains with occasional -1 losses -> defined, bullish RSI
    increments = ([3, 3, 3, 3, 3, -1] * 10)
    s = pd.Series(np.concatenate([[100.0], 100 + np.cumsum(increments)]))
    rsi = compute_rsi(s, period=14)
    assert rsi.iloc[-1] > 70


def test_session_vwap_constant_price_equals_price():
    df = _day_df([10.0] * 6)           # 06:00..06:25, all in session
    vw = session_vwap(df, DAY)
    assert np.allclose(vw.to_numpy(), 10.0)


def test_session_vwap_resets_per_day():
    d1 = _day_df([10.0] * 3, start="2026-06-01 06:00")
    d2 = _day_df([20.0] * 3, start="2026-06-02 06:00")
    df = pd.concat([d1, d2])
    vw = session_vwap(df, DAY)
    # day-2 vwap reflects only day-2 prices, not blended with day-1
    assert np.allclose(vw.loc[d2.index].to_numpy(), 20.0)


def test_session_vwap_nan_outside_session():
    # one bar inside the day session, one bar after the close (13:30)
    df = _day_df([10.0], start="2026-06-01 06:00")
    after = _day_df([10.0], start="2026-06-01 13:30")
    full = pd.concat([df, after])
    vw = session_vwap(full, DAY)
    assert not np.isnan(vw.iloc[0])
    assert np.isnan(vw.iloc[1])


def test_rsi_vwap_registered_and_long_only():
    strat = get("rsi_vwap")()
    df = _day_df([10, 9, 8, 9, 10, 11, 12, 13])
    sig = strat.signals(df, strat.defaults, DAY)
    assert isinstance(sig, Signals)
    assert sig.short_entry is None
    assert len(sig.long_entry) == len(df)
    # entries never fire when price is at/below VWAP (the confluence rule)
    vw = session_vwap(df, DAY)
    bad = sig.long_entry.to_numpy() & (df["Close"].to_numpy() <= vw.to_numpy())
    assert bad.sum() == 0
