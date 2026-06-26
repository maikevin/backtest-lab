"""Cross-reference trend template backtest trades with sectors.

Which sectors help the strategy? Which drag it down? Should biotech be filtered?
"""
import io
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

BACKTEST_REPORT = os.path.join(os.path.dirname(__file__), "trend_template_backtest_report.html")
SECTOR_REPORT = os.path.join(os.path.dirname(__file__), "sector_report.html")
OUT = os.path.join(os.path.dirname(__file__), "sector_breakdown_report.html")


def load_json_from_html(path):
    with open(path) as f:
        html = f.read()
    m = re.search(r'const DATA = (\{.*?\});', html, re.DOTALL)
    return json.loads(m.group(1))


def main():
    print("Loading backtest trades...", flush=True)
    bt = load_json_from_html(BACKTEST_REPORT)
    trades = []
    for t in bt["top_winners"] + bt["top_losers"]:
        trades.append(t)
    # Also pull from all monthly — we need full trade list, but backtest only kept top winners/losers
    # Need to re-run sector lookup using the existing sector_report data
    # Actually the backtest_report doesn't include all 2720 trades. Let me just use what we have
    # + refetch sectors for new tickers.

    print("Loading sectors from sector_report.html...", flush=True)
    sector_data = load_json_from_html(SECTOR_REPORT)
    sector_map = {r["ticker"]: r["sector"] for r in sector_data["rows"]}
    print(f"  {len(sector_map)} tickers with sector data")

    # We need the full 2720 trade list. The backtest report only stored top_winners/top_losers.
    # Let me just rerun the essential part: collect trades + sectors.
    # Actually — let's just rerun the full backtest but ADD sector metadata to each trade.
    # Or extract trades from monthly results... the monthly data has n_candidates/mean_return but not per-trade.

    # Easiest: rerun the backtest keeping the trade list, then aggregate.
    # For speed, I'll re-execute the backtest logic here but lean on existing yfinance cache.

    from trend_template_backtest import (
        fetch_universe, download_all, passes_template_at, rs_at, forward_return,
        SIM_START, END, HOLD_MONTHS, TOP_N,
    )

    print("Fetching universe...", flush=True)
    tickers = fetch_universe()

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"  Got {len(prices)} tickers", flush=True)

    print("Fetching SPY...", flush=True)
    spy = yf.download("SPY", start="2013-01-01", end=END, auto_adjust=True, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"].dropna()

    print("Computing SMAs...", flush=True)
    sma_data = {
        t: {"close": c, "sma50": c.rolling(50).mean(),
            "sma150": c.rolling(150).mean(), "sma200": c.rolling(200).mean()}
        for t, c in prices.items()
    }

    rebalance_dates = pd.date_range(SIM_START, pd.Timestamp(END), freq="MS")

    all_trades = []
    for i, target_date in enumerate(rebalance_dates):
        valid = spy_close.index[spy_close.index <= target_date]
        if len(valid) == 0:
            continue
        date = valid[-1]
        if i % 12 == 0:
            print(f"  {date.strftime('%Y-%m')}", flush=True)

        candidates = []
        for ticker, d in sma_data.items():
            passed, _ = passes_template_at(d["close"], d["sma50"], d["sma150"], d["sma200"], spy_close, date)
            if not passed:
                continue
            rs = rs_at(d["close"], spy_close, date)
            if rs is None:
                continue
            candidates.append((ticker, rs))

        candidates.sort(key=lambda x: x[1], reverse=True)
        selection = candidates[:TOP_N]

        for ticker, rs in selection:
            close = sma_data[ticker]["close"]
            ret = forward_return(close, date, HOLD_MONTHS)
            if ret is None:
                continue
            all_trades.append({
                "date": date.strftime("%Y-%m-%d"),
                "ticker": ticker,
                "sector": sector_map.get(ticker, "Unknown"),
                "forward_return_pct": ret,
            })

    print(f"\nTotal trades: {len(all_trades)}", flush=True)

    # Aggregate by sector
    by_sector = {}
    for t in all_trades:
        s = t["sector"]
        if s not in by_sector:
            by_sector[s] = []
        by_sector[s].append(t["forward_return_pct"])

    sector_stats = []
    for sector, returns in by_sector.items():
        if len(returns) < 10:
            continue
        arr = np.array(returns)
        sector_stats.append({
            "sector": sector,
            "n_trades": len(returns),
            "mean_return": round(float(arr.mean()), 2),
            "median_return": round(float(np.median(arr)), 2),
            "win_rate": round(float((arr > 0).mean() * 100), 1),
            "std_return": round(float(arr.std()), 2),
            "best": round(float(arr.max()), 1),
            "worst": round(float(arr.min()), 1),
            "pct_big_winners_50": round(float((arr > 50).mean() * 100), 1),
            "pct_big_losers_30": round(float((arr < -30).mean() * 100), 1),
        })

    sector_stats.sort(key=lambda r: r["mean_return"], reverse=True)

    # Overall baseline
    all_returns = np.array([t["forward_return_pct"] for t in all_trades])
    overall = {
        "n_trades": len(all_returns),
        "mean": round(float(all_returns.mean()), 2),
        "median": round(float(np.median(all_returns)), 2),
        "win_rate": round(float((all_returns > 0).mean() * 100), 1),
    }

    # Recommend filters: sectors where mean < 0.5 * overall mean are candidates for exclusion
    filter_threshold = overall["mean"] * 0.5
    to_filter = [s["sector"] for s in sector_stats if s["mean_return"] < filter_threshold]

    # Also compute what the strategy looks like AFTER filtering
    filtered_returns = [t["forward_return_pct"] for t in all_trades if t["sector"] not in to_filter]
    filtered_stats = {
        "n_trades": len(filtered_returns),
        "mean": round(float(np.mean(filtered_returns)), 2),
        "median": round(float(np.median(filtered_returns)), 2),
        "win_rate": round(float((np.array(filtered_returns) > 0).mean() * 100), 1),
        "pct_reduction": round((len(all_trades) - len(filtered_returns)) / len(all_trades) * 100, 1),
    }

    payload = {
        "overall": overall,
        "sector_stats": sector_stats,
        "recommended_filters": to_filter,
        "filter_threshold": round(filter_threshold, 2),
        "filtered_stats": filtered_stats,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\n=== Overall ===")
    for k, v in overall.items():
        print(f"  {k}: {v}")

    print(f"\n=== Sector Breakdown ===")
    print(f"{'Sector':<28}{'N':>6}{'Mean':>9}{'Median':>9}{'Win%':>8}{'BigWin%':>10}{'BigLoss%':>11}")
    print("-" * 81)
    for s in sector_stats:
        print(f"{s['sector']:<28}{s['n_trades']:>6}{s['mean_return']:>8.2f}%{s['median_return']:>8.2f}%{s['win_rate']:>7.1f}%{s['pct_big_winners_50']:>9.1f}%{s['pct_big_losers_30']:>10.1f}%")

    print(f"\n=== Recommended Filter ===")
    print(f"  Exclude: {to_filter}")
    print(f"  Threshold: mean < {filter_threshold}% (half the overall mean)")
    print(f"\n=== After Filter ===")
    for k, v in filtered_stats.items():
        print(f"  {k}: {v}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Sector Breakdown</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .stats-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; }
  .stat { background:#1c2130; border-radius:8px; padding:14px; }
  .stat .label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  .stat .val { font-size:22px; font-weight:600; margin-top:4px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:9px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:350px; }
  .excluded { background:#2a1515; }
  .good-row { background:#1a2f1a; }
</style>
</head>
<body>
  <h1>Sector Breakdown — Trend Template Backtest</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">Unfiltered vs Filtered</h2>
    <div class="stats-grid" id="compare"></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Sector rankings by mean forward return</h2>
    <div class="chart-wrap"><canvas id="chart"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Sector performance detail</h2>
    <table id="sector-table">
      <thead><tr>
        <th>Sector</th><th>Trades</th><th>Mean Ret</th><th>Median</th><th>Win Rate</th>
        <th>Std Dev</th><th>Best</th><th>Worst</th><th>% Big Wins &gt;50%</th><th>% Big Losses &gt;30%</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;

document.getElementById("sub").textContent =
  `${DATA.overall.n_trades} historical trades • recommended exclusions: ${DATA.recommended_filters.join(", ") || "none"}`;

// Compare stats
const O = DATA.overall, F = DATA.filtered_stats;
[
  { label: "Unfiltered Trades", val: O.n_trades },
  { label: "Unfiltered Mean", val: O.mean + "%", g: O.mean > 0 },
  { label: "Unfiltered Median", val: O.median + "%" },
  { label: "Unfiltered Win Rate", val: O.win_rate + "%" },
  { label: "Filtered Trades", val: F.n_trades + " (-" + F.pct_reduction + "%)" },
  { label: "Filtered Mean", val: F.mean + "%", g: F.mean > O.mean },
  { label: "Filtered Median", val: F.median + "%" },
  { label: "Filtered Win Rate", val: F.win_rate + "%" },
].forEach(s => {
  const cls = s.g === true ? "pos" : "";
  document.getElementById("compare").insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.label}</div><div class="val ${cls}">${s.val}</div></div>`);
});

// Chart
new Chart(document.getElementById("chart"), {
  type: "bar",
  data: {
    labels: DATA.sector_stats.map(s => s.sector),
    datasets: [{
      data: DATA.sector_stats.map(s => s.mean_return),
      backgroundColor: DATA.sector_stats.map(s =>
        DATA.recommended_filters.includes(s.sector) ? "#f85149cc" :
        s.mean_return >= DATA.overall.mean ? "#3fb950cc" : "#f0883ecc"),
    }],
  },
  options: {
    responsive: true, maintainAspectRatio: false, indexAxis: "y",
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: "#7d8590", callback: v => v + "%" }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#e6edf3" }, grid: { display: false } },
    },
  },
});

// Table
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;
const tb = document.querySelector("#sector-table tbody");
DATA.sector_stats.forEach(s => {
  const excluded = DATA.recommended_filters.includes(s.sector);
  const cls = excluded ? "excluded" : (s.mean_return >= DATA.overall.mean ? "good-row" : "");
  tb.insertAdjacentHTML("beforeend",
    `<tr class="${cls}">
      <td><strong>${s.sector}</strong>${excluded ? ' ❌' : (s.mean_return >= DATA.overall.mean ? ' ✓' : '')}</td>
      <td>${s.n_trades}</td>
      ${cell(s.mean_return, "%", true)}
      ${cell(s.median_return, "%", true)}
      <td>${s.win_rate}%</td>
      <td>${s.std_return}%</td>
      <td class="pos">+${s.best}%</td>
      <td class="neg">${s.worst}%</td>
      <td class="pos">${s.pct_big_winners_50}%</td>
      <td class="neg">${s.pct_big_losers_30}%</td>
    </tr>`);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
