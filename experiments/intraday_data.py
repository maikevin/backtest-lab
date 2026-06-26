"""5-minute intraday loader with PST session tagging.

yfinance free tier limits 5m bars to ~60 days of history.
"""
import os
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

PST = "America/Los_Angeles"

# PST session windows (24h). "post" wraps overnight until pre-market opens.
PRE_START = 1 * 60        # 01:00
REG_START = 6 * 60 + 30   # 06:30
REG_END   = 13 * 60       # 13:00
# post = everything from 13:00 → 01:00 next day (wraps midnight)


def tag_session(ts: pd.Timestamp) -> str:
    m = ts.hour * 60 + ts.minute
    if PRE_START <= m < REG_START:
        return "pre"
    if REG_START <= m < REG_END:
        return "regular"
    return "post"  # 13:00–24:00 and 00:00–01:00


def load_intraday(ticker: str = "SPY", days: int = 59) -> pd.DataFrame:
    """Fetch 5-minute bars with extended hours, tagged with PST session."""
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=days)
    cache_path = os.path.join(
        CACHE_DIR, f"{ticker}_5m_{start.date()}_{end.date()}.parquet"
    )
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="5m",
        prepost=True,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(PST)

    df["session"] = [tag_session(ts) for ts in df.index]

    df.to_parquet(cache_path)
    return df


def session_close(df: pd.DataFrame, session: str) -> pd.Series:
    """Return close-price series for one session only."""
    return df[df["session"] == session]["Close"]
