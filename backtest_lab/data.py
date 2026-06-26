"""Cached OHLCV loader.

Loads bars for any ticker / interval / date range via yfinance, caching each
result as a parquet keyed by ticker, interval, and date range. A cache hit
never touches the network. Index is timezone-aware (default US/Pacific).

Note: yfinance only serves intraday (e.g. 5m) data for roughly the trailing
60 days, so old intraday ranges cannot be re-fetched once they age out.
"""
import os

import pandas as pd
import yfinance as yf

PST = "America/Los_Angeles"
CACHE_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "cache")


def cache_key(ticker, interval, start, end):
    """Filesystem-safe parquet filename for a (ticker, interval, range)."""
    safe = ticker.replace("=", "_")
    return f"{safe}_{interval}_{start.date()}_{end.date()}.parquet"


def load(ticker, interval="5m", days=59, start=None, end=None,
         prepost=True, tz=PST, cache_dir=CACHE_DIR):
    """Return a tz-aware OHLCV DataFrame for ``ticker``.

    Date range is either ``start``/``end`` (inclusive of start, exclusive of
    end, matching yfinance) or the trailing ``days`` ending today. Results are
    parquet-cached under ``cache_dir``; a cache hit avoids the network.
    """
    end = pd.Timestamp.today().normalize() if end is None else pd.Timestamp(end)
    start = (end - pd.Timedelta(days=days)) if start is None else pd.Timestamp(start)

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, cache_key(ticker, interval, start, end))
    if os.path.exists(path):
        return pd.read_parquet(path)

    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval=interval,
        prepost=prepost,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(tz)
    df.to_parquet(path)
    return df
