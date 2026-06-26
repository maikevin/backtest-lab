"""Fetch Russell 3000 via iShares IWV CSV WITH market cap estimates.

Returns a DataFrame with: ticker, weight_pct, market_cap_est, sector, name.
Market cap is derived from weight × R3000 total cap (~$55T).
"""
import io
import os

import pandas as pd
import requests

CACHE = os.path.join(os.path.dirname(__file__), "cache", "universe_r3000_enriched.parquet")
os.makedirs(os.path.dirname(CACHE), exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
IWV_URL = ("https://www.ishares.com/us/products/239714/"
           "ishares-russell-3000-etf/1467271812596.ajax"
           "?fileType=csv&fileName=IWV_holdings&dataType=fund")

# Approximate Russell 3000 total market cap (updated periodically; doesn't need to be exact)
R3000_TOTAL_CAP_USD = 55e12  # ~$55 trillion


def fetch_enriched(force_refresh=False):
    if not force_refresh and os.path.exists(CACHE):
        # Note: parquet reads are still slow on this machine due to sandbox
        # so we also cache as CSV
        csv_cache = CACHE.replace(".parquet", ".csv")
        if os.path.exists(csv_cache):
            return pd.read_csv(csv_cache)

    print("Fetching iShares IWV CSV...")
    r = requests.get(IWV_URL, headers=UA, timeout=45)
    r.raise_for_status()

    lines = r.text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith('"Ticker"') or l.startswith("Ticker,")), None)
    if start is None:
        raise ValueError("Couldn't find header row")
    body = "\n".join(lines[start:])
    df = pd.read_csv(io.StringIO(body))

    # Find the right columns (iShares CSV column names vary slightly)
    ticker_col = "Ticker"
    weight_col = next((c for c in df.columns if "Weight" in c), None)
    name_col = next((c for c in df.columns if c in ("Name", "Security")), None)
    sector_col = next((c for c in df.columns if c == "Sector"), None)
    value_col = next((c for c in df.columns if "Market Value" in c or "Market value" in c), None)

    if weight_col is None:
        raise ValueError(f"Couldn't find Weight column in {list(df.columns)}")

    # Clean
    df[ticker_col] = df[ticker_col].astype(str).str.strip().str.replace(".", "-", regex=False)
    df[weight_col] = pd.to_numeric(df[weight_col].astype(str).str.replace("%", "").str.replace(",", ""), errors="coerce")

    # Filter invalid rows
    df = df[df[ticker_col].str.len() > 0]
    df = df[df[ticker_col].str.match(r"^[A-Z\-]+$", na=False)]
    df = df[df[weight_col].notna() & (df[weight_col] > 0)]

    # Derive market cap estimate from weight
    df["market_cap_est"] = (df[weight_col] / 100) * R3000_TOTAL_CAP_USD

    out = pd.DataFrame({
        "ticker": df[ticker_col],
        "weight_pct": df[weight_col],
        "market_cap_est": df["market_cap_est"],
        "name": df[name_col] if name_col else "",
        "sector": df[sector_col] if sector_col else "",
    }).sort_values("market_cap_est", ascending=False).reset_index(drop=True)

    # Cache as CSV to avoid parquet read hang
    csv_cache = CACHE.replace(".parquet", ".csv")
    out.to_csv(csv_cache, index=False)
    print(f"  ✓ Got {len(out)} stocks with market cap data")
    return out


def get_tickers_by_cap(min_cap=None, max_cap=None, force_refresh=False):
    df = fetch_enriched(force_refresh=force_refresh)
    if min_cap is not None:
        df = df[df["market_cap_est"] >= min_cap]
    if max_cap is not None:
        df = df[df["market_cap_est"] <= max_cap]
    return sorted(df["ticker"].tolist()), df


if __name__ == "__main__":
    df = fetch_enriched(force_refresh=True)
    print(f"\nTotal: {len(df)} stocks")
    print(f"\nMarket cap distribution:")
    tiers = [
        ("Mega >$200B",    200e9, None),
        ("Large $10-200B", 10e9,  200e9),
        ("Mid $2-10B",     2e9,   10e9),
        ("Small $300M-2B", 300e6, 2e9),
        ("Micro <$300M",   None,  300e6),
    ]
    for label, lo, hi in tiers:
        mask = pd.Series([True] * len(df))
        if lo is not None:
            mask &= df["market_cap_est"] >= lo
        if hi is not None:
            mask &= df["market_cap_est"] < hi
        print(f"  {label:<20} {mask.sum():>5}")

    print(f"\nTop 10 by cap:")
    for _, r in df.head(10).iterrows():
        print(f"  {r['ticker']:<8} ${r['market_cap_est']/1e9:>8.1f}B  {r.get('name', '')[:40]}")

    print(f"\nSmallest 10 (still >$300M):")
    small = df[df["market_cap_est"] >= 300e6].tail(10)
    for _, r in small.iterrows():
        print(f"  {r['ticker']:<8} ${r['market_cap_est']/1e6:>8.1f}M  {r.get('name', '')[:40]}")
