"""Fetch a universe of ~1000 popular tickers from public sources."""
import io
import os
import pandas as pd
import requests

CACHE = os.path.join(os.path.dirname(__file__), "cache", "universe.parquet")
os.makedirs(os.path.dirname(CACHE), exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def _read_html(url):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return pd.read_html(io.StringIO(r.text))


def _extract_symbols(tables, candidates=("Symbol", "Ticker", "Ticker symbol")):
    for tbl in tables:
        for col in candidates:
            if col in tbl.columns:
                return tbl[col].astype(str).str.replace(".", "-", regex=False).tolist()
    return []


def fetch_universe(refresh: bool = False) -> list:
    if not refresh and os.path.exists(CACHE):
        return pd.read_parquet(CACHE)["ticker"].tolist()

    tickers = set()

    sources = [
        ("S&P 500",     "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("Nasdaq 100",  "https://en.wikipedia.org/wiki/Nasdaq-100"),
        ("Russell 1000","https://en.wikipedia.org/wiki/Russell_1000_Index"),
    ]
    for name, url in sources:
        try:
            tables = _read_html(url)
            syms = _extract_symbols(tables)
            print(f"  {name}: {len(syms)} symbols")
            tickers.update(syms)
        except Exception as e:
            print(f"  {name} fetch failed: {e}")

    # Clean
    tickers = {t.strip().upper() for t in tickers if t and t.replace("-", "").isalpha()}
    tickers = sorted(tickers)
    pd.DataFrame({"ticker": tickers}).to_parquet(CACHE)
    return tickers


if __name__ == "__main__":
    t = fetch_universe(refresh=True)
    print(f"Fetched {len(t)} unique tickers")
    print(t[:20], "...")
