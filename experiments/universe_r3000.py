"""Fetch the Russell 3000 universe via iShares IWV CSV.

Falls back to S&P 1500 (S&P 500 + 400 + 600) union if iShares blocks us.
"""
import io
import os

import pandas as pd
import requests

CACHE = os.path.join(os.path.dirname(__file__), "cache", "universe_r3000.txt")
os.makedirs(os.path.dirname(CACHE), exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def from_ishares_iwv():
    """iShares IWV (Russell 3000 ETF) holdings CSV — the gold standard source."""
    url = ("https://www.ishares.com/us/products/239714/"
           "ishares-russell-3000-etf/1467271812596.ajax"
           "?fileType=csv&fileName=IWV_holdings&dataType=fund")
    r = requests.get(url, headers=UA, timeout=45)
    r.raise_for_status()
    # iShares CSVs have 9 header rows before the actual table
    text = r.text
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"Ticker"') or l.startswith("Ticker,")), None)
    if start is None:
        raise ValueError("Couldn't find header row in iShares CSV")
    body = "\n".join(lines[start:])
    df = pd.read_csv(io.StringIO(body))
    col = "Ticker" if "Ticker" in df.columns else df.columns[0]
    tickers = df[col].dropna().astype(str).str.strip()
    # Filter out cash, "-", invalid
    tickers = tickers[tickers.str.len() > 0]
    tickers = tickers[~tickers.str.contains(r"[^A-Z\-\.]", regex=True, na=False)]
    tickers = tickers.str.replace(".", "-", regex=False)
    return sorted(set(tickers))


def from_wikipedia_fallback():
    """S&P 1500 via S&P 500 + 400 + 600 Wikipedia tables."""
    sources = [
        ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("S&P 400", "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"),
        ("S&P 600", "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"),
        ("Russell 1000", "https://en.wikipedia.org/wiki/Russell_1000_Index"),
    ]
    tickers = set()
    for name, url in sources:
        try:
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            tables = pd.read_html(io.StringIO(r.text))
            before = len(tickers)
            for tbl in tables:
                for col in ("Symbol", "Ticker", "Ticker symbol"):
                    if col in tbl.columns:
                        syms = tbl[col].astype(str).str.replace(".", "-", regex=False).tolist()
                        tickers.update(syms)
                        break
            print(f"  {name}: +{len(tickers) - before}")
        except Exception as e:
            print(f"  {name}: {e}")
    cleaned = {t.strip().upper() for t in tickers if t and t.replace("-", "").isalpha()}
    return sorted(cleaned)


def fetch_r3000(force_refresh=False):
    if not force_refresh and os.path.exists(CACHE):
        with open(CACHE) as f:
            return [l.strip() for l in f if l.strip()]

    print("Trying iShares IWV CSV...")
    try:
        tickers = from_ishares_iwv()
        print(f"  ✓ Got {len(tickers)} from iShares")
    except Exception as e:
        print(f"  ✗ iShares failed: {e}")
        print("Falling back to S&P 1500 via Wikipedia...")
        tickers = from_wikipedia_fallback()
        print(f"  ✓ Got {len(tickers)} from fallback")

    with open(CACHE, "w") as f:
        f.write("\n".join(tickers))
    return tickers


if __name__ == "__main__":
    t = fetch_r3000(force_refresh=True)
    print(f"\nTotal: {len(t)}")
    print(f"Sample: {t[:20]}")
