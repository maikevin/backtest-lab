"""Cross-reference DCA bulk results with sector/industry data.

Reads the existing dca_bulk_report.html payload, fetches sectors from yfinance,
and emits a sector breakdown report.
"""
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "sector_report.html")
REPORT = os.path.join(os.path.dirname(__file__), "dca_bulk_report.html")


def load_dca_results():
    with open(REPORT) as f:
        html = f.read()
    m = re.search(r'const DATA = (\{.*?\});', html, re.DOTALL)
    return json.loads(m.group(1))


def fetch_sectors(tickers):
    """Fetch sector + industry for each ticker via yfinance .info."""
    sectors = {}
    total = len(tickers)
    for i, t in enumerate(tickers, 1):
        if i % 50 == 0:
            print(f"  {i}/{total}", flush=True)
        try:
            info = yf.Ticker(t).info
            sectors[t] = {
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
            }
        except Exception:
            sectors[t] = {"sector": "Unknown", "industry": "Unknown"}
        if i % 20 == 0:
            time.sleep(0.3)
    return sectors


def main():
    print("Loading DCA results...")
    data = load_dca_results()
    rows = data["rows"]
    tickers = [r["ticker"] for r in rows]
    print(f"  {len(rows)} tickers")

    print("Fetching sector data from yfinance...")
    sectors = fetch_sectors(tickers)

    # Merge
    for r in rows:
        s = sectors.get(r["ticker"], {})
        r["sector"] = s.get("sector", "Unknown")
        r["industry"] = s.get("industry", "Unknown")

    # Per-sector aggregation
    sector_data = {}
    for r in rows:
        s = r["sector"]
        if s not in sector_data:
            sector_data[s] = []
        sector_data[s].append(r)

    sector_summary = []
    for sector, members in sorted(sector_data.items()):
        irrs = [m["best_irr"] for m in members]
        edges = [m["rsi_dip_edge"] for m in members]
        dip_wins = sum(1 for m in members if m["best_variant"] != "DCA Annual")
        best_ticker = max(members, key=lambda m: m["best_irr"])
        worst_ticker = min(members, key=lambda m: m["best_irr"])
        sector_summary.append({
            "sector": sector,
            "count": len(members),
            "mean_irr": round(float(np.mean(irrs)), 2),
            "median_irr": round(float(np.median(irrs)), 2),
            "mean_rsi_edge": round(float(np.mean(edges)), 2),
            "pct_dip_wins": round(dip_wins / len(members) * 100, 1),
            "best": {"ticker": best_ticker["ticker"], "irr": best_ticker["best_irr"]},
            "worst": {"ticker": worst_ticker["ticker"], "irr": worst_ticker["best_irr"]},
            "irr_distribution": [round(x, 2) for x in irrs],
        })
    sector_summary.sort(key=lambda x: x["mean_irr"], reverse=True)

    # Top industries where RSI dip-buying actually helps
    industry_data = {}
    for r in rows:
        ind = r["industry"]
        if ind not in industry_data:
            industry_data[ind] = []
        industry_data[ind].append(r)

    industry_dip = []
    for ind, members in industry_data.items():
        if len(members) < 3:
            continue
        edges = [m["rsi_dip_edge"] for m in members]
        dip_wins = sum(1 for m in members if m["best_variant"] != "DCA Annual")
        industry_dip.append({
            "industry": ind,
            "count": len(members),
            "mean_edge": round(float(np.mean(edges)), 2),
            "pct_dip_wins": round(dip_wins / len(members) * 100, 1),
        })
    industry_dip_positive = sorted([i for i in industry_dip if i["mean_edge"] > 0],
                                    key=lambda x: x["mean_edge"], reverse=True)[:20]
    industry_dip_negative = sorted([i for i in industry_dip if i["mean_edge"] < 0],
                                    key=lambda x: x["mean_edge"])[:20]

    payload = {
        "n_tickers": len(rows),
        "sectors": sector_summary,
        "industry_dip_positive": industry_dip_positive,
        "industry_dip_negative": industry_dip_negative,
        "rows": [{k: v for k, v in r.items()} for r in rows],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\nSector rankings by mean IRR:")
    print(f"{'Sector':<30}{'N':>5}{'Mean IRR':>10}{'RSI Edge':>10}{'%Dip Wins':>11}")
    print("-" * 66)
    for s in sector_summary:
        print(f"{s['sector']:<30}{s['count']:>5}{s['mean_irr']:>9.1f}%{s['mean_rsi_edge']:>9.2f}%{s['pct_dip_wins']:>10.1f}%")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Sector Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:9px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:350px; margin-bottom:16px; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
  .sector-card { background:var(--panel); border-radius:10px; padding:16px; margin-bottom:12px; }
  .sector-card h3 { margin:0 0 8px; font-size:14px; }
  .sector-card .meta { color:var(--muted); font-size:11px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>Sector Analysis — DCA performance by sector & industry</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">Sector rankings by mean DCA IRR</h2>
    <div class="chart-wrap"><canvas id="sector-chart"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Sector breakdown</h2>
    <table id="sector-table">
      <thead><tr>
        <th>Sector</th><th>Tickers</th><th>Mean IRR</th><th>Median IRR</th>
        <th>RSI Dip Edge</th><th>% Dip Wins</th><th>Best Ticker</th><th>Worst Ticker</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">📈 Industries where RSI dip-buying helps</h2>
      <table>
        <thead><tr><th>Industry</th><th>N</th><th>Mean Edge</th><th>% Dip Wins</th></tr></thead>
        <tbody id="ind-pos"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">📉 Industries where RSI dip-buying hurts</h2>
      <table>
        <thead><tr><th>Industry</th><th>N</th><th>Mean Edge</th><th>% Dip Wins</th></tr></thead>
        <tbody id="ind-neg"></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Sector IRR distributions</h2>
    <div class="chart-wrap" style="height:450px"><canvas id="box-chart"></canvas></div>
  </div>

<script>
const DATA = __DATA__;
const SECTOR_COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#ffd700","#00d4ff","#ff6ec7","#a8b3bd","#79c0ff","#b392f0","#85e89d"];

document.getElementById("sub").textContent = `${DATA.n_tickers} tickers with sector/industry data`;

const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;

// Sector bar chart
new Chart(document.getElementById("sector-chart"), {
  type: "bar",
  data: {
    labels: DATA.sectors.map(s => s.sector),
    datasets: [{
      label: "Mean IRR %",
      data: DATA.sectors.map(s => s.mean_irr),
      backgroundColor: DATA.sectors.map((_, i) => SECTOR_COLORS[i % SECTOR_COLORS.length]),
    }],
  },
  options: {
    responsive: true, maintainAspectRatio: false, indexAxis: "y",
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { color: "#7d8590", callback: v => v + "%" }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#e6edf3", font: { size: 11 } }, grid: { display: false } },
    },
  },
});

// Sector table
const stBody = document.querySelector("#sector-table tbody");
DATA.sectors.forEach(s => {
  stBody.insertAdjacentHTML("beforeend",
    `<tr>
      <td><strong>${s.sector}</strong></td>
      <td>${s.count}</td>
      ${cell(s.mean_irr, "%", true)}
      ${cell(s.median_irr, "%", true)}
      ${cell(s.mean_rsi_edge, "%", true)}
      <td>${s.pct_dip_wins}%</td>
      <td class="pos">${s.best.ticker} (${s.best.irr}%)</td>
      <td class="neg">${s.worst.ticker} (${s.worst.irr}%)</td>
    </tr>`);
});

// Industry tables
const fillInd = (id, rows) => {
  const tb = document.getElementById(id);
  rows.forEach(r => {
    tb.insertAdjacentHTML("beforeend",
      `<tr><td>${r.industry}</td><td>${r.count}</td>
       ${cell(r.mean_edge, "%", true)}<td>${r.pct_dip_wins}%</td></tr>`);
  });
};
fillInd("ind-pos", DATA.industry_dip_positive);
fillInd("ind-neg", DATA.industry_dip_negative);

// Box-plot style: min, Q1, median, Q3, max per sector as floating bars
const sectors = DATA.sectors;
const medians = sectors.map(s => {
  const sorted = [...s.irr_distribution].sort((a, b) => a - b);
  const q1 = sorted[Math.floor(sorted.length * 0.25)];
  const q3 = sorted[Math.floor(sorted.length * 0.75)];
  const med = sorted[Math.floor(sorted.length * 0.5)];
  const lo = sorted[Math.floor(sorted.length * 0.1)];
  const hi = sorted[Math.floor(sorted.length * 0.9)];
  return { q1, q3, med, lo, hi };
});

new Chart(document.getElementById("box-chart"), {
  type: "bar",
  data: {
    labels: sectors.map(s => s.sector),
    datasets: [
      { label: "10th pctile", data: medians.map(m => m.lo), backgroundColor: "#f8514966" },
      { label: "Q1→Median", data: medians.map(m => m.med - m.q1), backgroundColor: "#58a6ff88" },
      { label: "Median→Q3", data: medians.map(m => m.q3 - m.med), backgroundColor: "#3fb95088" },
      { label: "90th pctile", data: medians.map(m => m.hi - m.q3), backgroundColor: "#ffd70066" },
    ],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { labels: { color: "#e6edf3" } } },
    scales: {
      x: { stacked: true, ticks: { color: "#7d8590", maxRotation: 45 }, grid: { display: false } },
      y: { stacked: true, ticks: { color: "#7d8590", callback: v => v + "%" }, grid: { color: "#21262d" },
           title: { display: true, text: "IRR %", color: "#7d8590" } },
    },
  },
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
