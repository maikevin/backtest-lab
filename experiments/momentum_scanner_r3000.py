"""Momentum scanner on Russell 3000 universe.

Reuses logic from momentum_scanner.py but swaps the universe source.
Produces momentum_r3000_report.html + compares to existing Russell 1000 results.
"""
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from momentum_scanner import (
    check_trend_template, check_breakout, compute_rs_ranks, TEMPLATE,
    BATCH_SIZE,
)
from universe_r3000 import fetch_r3000

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "momentum_r3000_report.html")
COMPARE_SOURCE = os.path.join(os.path.dirname(__file__), "momentum_report.html")
START = (pd.Timestamp.today() - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
END = pd.Timestamp.today().strftime("%Y-%m-%d")


def download_all(tickers):
    out = {}
    n = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        if (i // BATCH_SIZE + 1) % 5 == 0 or i == 0:
            print(f"  batch {i // BATCH_SIZE + 1}/{n}", flush=True)
        try:
            df = yf.download(" ".join(chunk), start=START, end=END, auto_adjust=True,
                             progress=False, group_by="ticker", threads=True)
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 250:
                        out[t] = sub
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return out


def load_r1000_tickers():
    """Get the top 100 from the existing Russell 1000 scan for comparison."""
    if not os.path.exists(COMPARE_SOURCE):
        return set()
    with open(COMPARE_SOURCE) as f:
        html = f.read()
    m = re.search(r'const DATA = (\{.*?\});', html, re.DOTALL)
    if not m:
        return set()
    data = json.loads(m.group(1))
    return {r["ticker"] for r in data.get("trend_leaders", [])}


def main():
    print("Fetching Russell 3000 universe...", flush=True)
    tickers = fetch_r3000()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices (this takes longer — 2.5x more tickers)...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers with valid data", flush=True)

    print("Fetching SPY benchmark...", flush=True)
    spy = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"]

    print("Computing relative strength...", flush=True)
    rs_rank, _ = compute_rs_ranks(prices, spy_close)

    print("Scanning Trend Templates...", flush=True)
    trend_leaders = []
    for ticker, df in prices.items():
        rr = rs_rank.get(ticker, 0)
        r = check_trend_template(df, rr)
        if r is not None:
            r["ticker"] = ticker
            trend_leaders.append(r)
    trend_leaders.sort(key=lambda r: r["score"], reverse=True)

    print("Scanning Breakouts...", flush=True)
    breakouts = []
    for ticker, df in prices.items():
        r = check_breakout(df)
        if r is not None:
            r["ticker"] = ticker
            r["rs_rank"] = rs_rank.get(ticker, 0)
            breakouts.append(r)
    breakouts.sort(key=lambda r: (r["rs_rank"], r["score"]), reverse=True)

    # Load R1000 picks for comparison
    r1000_tickers = load_r1000_tickers()

    # Tag new names not in R1000
    for r in trend_leaders:
        r["new_vs_r1000"] = r["ticker"] not in r1000_tickers

    new_names_top_100 = [r for r in trend_leaders[:100] if r["new_vs_r1000"]]
    print(f"\nOf top 100 leaders: {len(new_names_top_100)} are NEW vs Russell 1000 scan")

    payload = {
        "scan_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "n_scanned": len(prices),
        "n_universe": len(tickers),
        "trend_leaders": trend_leaders[:150],
        "breakouts": breakouts[:50],
        "squeeze_candidates": [],  # skip for speed — not the focus of this comparison
        "n_new_top_100": len(new_names_top_100),
        "new_leaders_top_20": [r for r in trend_leaders[:20] if r["new_vs_r1000"]],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    # Small additions for the comparison banner
    banner = (
        f"<div style='background:#1a2f1a;border-left:3px solid #3fb950;"
        f"padding:12px 16px;border-radius:6px;margin-bottom:24px;font-size:13px'>"
        f"<strong>Russell 3000 expansion:</strong> scanned {len(prices)} tickers vs "
        f"1,005 in the Russell 1000 scan. <strong>{len(new_names_top_100)} of the top 100 "
        f"trend leaders are NEW names</strong> that weren't in the Russell 1000 list."
        f"</div>"
    )
    html = html.replace('<div class="sub" id="sub">', banner + '<div class="sub" id="sub">', 1)

    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\n=== Russell 3000 Top 20 Leaders ===")
    for i, r in enumerate(trend_leaders[:20], 1):
        marker = "🆕" if r["new_vs_r1000"] else "  "
        print(f"  {marker} {i:2}. {r['ticker']:<8} score {r['score']:<6}  RS {r['rs_rank']:<5}  off high {r['pct_off_high']}%  above low +{r['pct_above_low']}%")

    print(f"\n=== New names in top 20 ===")
    for r in trend_leaders[:20]:
        if r["new_vs_r1000"]:
            print(f"  {r['ticker']:<8}  ${r['close']:<10} RS {r['rs_rank']}")


if __name__ == "__main__":
    main()
