"""Small-cap momentum scanner — Russell 3000 + accurate market cap enrichment.

Workflow:
  1. Download prices for full Russell 3000 (~2,500 tickers)
  2. Run trend template scan
  3. For the top ~300 leaders, fetch real market cap from yfinance.info
  4. Partition into mega/large/mid/small/micro tiers
  5. Emit separate ranked lists per tier so you can pick your cap preference
"""
import json
import os
import time
import warnings

import pandas as pd
import yfinance as yf

from momentum_scanner import check_trend_template, compute_rs_ranks, BATCH_SIZE
from universe_r3000 import fetch_r3000

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "small_cap_report.html")
START = (pd.Timestamp.today() - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
END = pd.Timestamp.today().strftime("%Y-%m-%d")

CAP_TIERS = [
    ("Mega Cap", 200e9, None),
    ("Large Cap", 10e9, 200e9),
    ("Mid Cap", 2e9, 10e9),
    ("Small Cap", 300e6, 2e9),
    ("Micro Cap", 0, 300e6),
]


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


def enrich_market_caps(tickers, batch_sleep=0.1):
    """Fetch accurate market cap + sector from yfinance.info."""
    result = {}
    for i, t in enumerate(tickers, 1):
        if i % 25 == 0:
            print(f"  market cap {i}/{len(tickers)}", flush=True)
        try:
            info = yf.Ticker(t).info
            result[t] = {
                "market_cap": info.get("marketCap"),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "short_pct_float": info.get("shortPercentOfFloat"),
                "avg_volume": info.get("averageVolume"),
            }
        except Exception:
            result[t] = {}
        if i % 10 == 0:
            time.sleep(batch_sleep)
    return result


def tier_for(cap):
    if cap is None:
        return "Unknown"
    for name, lo, hi in CAP_TIERS:
        if lo is not None and cap < lo:
            continue
        if hi is not None and cap >= hi:
            continue
        return name
    return "Unknown"


def main():
    print("Fetching Russell 3000 universe...", flush=True)
    tickers = fetch_r3000()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers with data", flush=True)

    print("Fetching SPY for RS...", flush=True)
    spy = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"]

    print("Computing RS ranks...", flush=True)
    rs_rank, _ = compute_rs_ranks(prices, spy_close)

    print("Scanning trend templates...", flush=True)
    leaders = []
    for ticker, df in prices.items():
        rr = rs_rank.get(ticker, 0)
        r = check_trend_template(df, rr)
        if r is not None:
            r["ticker"] = ticker
            leaders.append(r)
    leaders.sort(key=lambda r: r["score"], reverse=True)
    print(f"  {len(leaders)} passed trend template")

    # Enrich top 300 with accurate market cap
    top_n = min(300, len(leaders))
    print(f"Enriching top {top_n} with market cap from yfinance...", flush=True)
    top_tickers = [r["ticker"] for r in leaders[:top_n]]
    info = enrich_market_caps(top_tickers)

    for r in leaders[:top_n]:
        meta = info.get(r["ticker"], {})
        r["market_cap"] = meta.get("market_cap")
        r["market_cap_b"] = round(meta["market_cap"] / 1e9, 2) if meta.get("market_cap") else None
        r["sector"] = meta.get("sector", "Unknown")
        r["tier"] = tier_for(meta.get("market_cap"))
        r["short_pct"] = round(meta["short_pct_float"] * 100, 2) if meta.get("short_pct_float") else None
        r["avg_volume"] = meta.get("avg_volume")

    # Partition into tiers
    tiers = {name: [] for name, _, _ in CAP_TIERS}
    for r in leaders[:top_n]:
        if r["tier"] in tiers:
            tiers[r["tier"]].append(r)

    # Sort each tier by score
    for name in tiers:
        tiers[name].sort(key=lambda r: r["score"], reverse=True)

    payload = {
        "scan_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "n_scanned": len(prices),
        "n_leaders": len(leaders),
        "n_enriched": top_n,
        "tiers": [{"name": name, "count": len(rows), "picks": rows[:25]}
                  for name, rows in tiers.items()],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    for name, rows in tiers.items():
        if not rows:
            continue
        print(f"\n=== {name} ({len(rows)} leaders) ===")
        for r in rows[:10]:
            cap = f"${r['market_cap_b']}B" if r['market_cap_b'] else "?"
            sector = r.get('sector', '?')[:20]
            print(f"  {r['ticker']:<8} {cap:<10} {sector:<22} RS {r['rs_rank']:<5} off high {r['pct_off_high']}%")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Small Cap Momentum</title>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:8px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .score { display:inline-block; padding:2px 8px; border-radius:10px; background:#58a6ff22; color:var(--accent); font-weight:600; }
  .tier-count { color:var(--muted); font-size:12px; font-weight:400; }
  .sector-tag { display:inline-block; padding:1px 8px; border-radius:10px; background:#21262d; color:var(--muted); font-size:10px; }
</style>
</head>
<body>
  <h1>Trend Leaders by Market Cap Tier</h1>
  <div class="sub" id="sub"></div>

  <div id="tiers"></div>

<script>
const DATA = __DATA__;
const TIER_COLORS = {
  "Mega Cap": "#7d8590",
  "Large Cap": "#58a6ff",
  "Mid Cap": "#3fb950",
  "Small Cap": "#ffd700",
  "Micro Cap": "#f0883e",
};

document.getElementById("sub").textContent =
  `Scanned ${DATA.n_scanned} Russell 3000 tickers • ${DATA.n_leaders} passed trend template • top ${DATA.n_enriched} enriched with market cap`;

const container = document.getElementById("tiers");
DATA.tiers.forEach(tier => {
  if (tier.picks.length === 0) return;
  const color = TIER_COLORS[tier.name] || "#7d8590";
  const panel = document.createElement("div");
  panel.className = "panel";
  panel.innerHTML = `
    <h2 style="margin-top:0;color:${color}">${tier.name} <span class="tier-count">(${tier.count} leaders, showing top ${tier.picks.length})</span></h2>
    <table>
      <thead><tr>
        <th>Ticker</th><th>Market Cap</th><th>Sector</th><th>Close</th><th>Score</th>
        <th>RS Rank</th><th>% Off 52w High</th><th>% Above 52w Low</th><th>Short %</th>
      </tr></thead>
      <tbody id="tbody-${tier.name.replace(/ /g, '-')}"></tbody>
    </table>
  `;
  container.appendChild(panel);

  const tbody = document.getElementById(`tbody-${tier.name.replace(/ /g, '-')}`);
  tier.picks.forEach(r => {
    tbody.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        <td>${r.market_cap_b ? '$' + r.market_cap_b + 'B' : '—'}</td>
        <td><span class="sector-tag">${r.sector || '—'}</span></td>
        <td>$${r.close}</td>
        <td><span class="score">${r.score}</span></td>
        <td class="pos">${r.rs_rank}</td>
        <td class="neg">${r.pct_off_high}%</td>
        <td class="pos">+${r.pct_above_low}%</td>
        <td>${r.short_pct !== null ? r.short_pct + '%' : '—'}</td>
      </tr>`);
  });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
