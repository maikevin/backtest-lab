"""DCA analysis across the full universe — all in-memory, no cache files.

Downloads all tickers via yfinance in batches, runs DCA variants on each,
ranks by IRR, and emits dca_bulk_report.html.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from engine import _rsi

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "dca_bulk_report.html")
START = "2010-01-01"
INITIAL = 10_000.0
ANNUAL = 10_000.0
BATCH_SIZE = 50


def fetch_universe():
    import requests, io
    UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    tickers = set()
    sources = [
        ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("Nasdaq 100", "https://en.wikipedia.org/wiki/Nasdaq-100"),
        ("Russell 1000", "https://en.wikipedia.org/wiki/Russell_1000_Index"),
    ]
    for name, url in sources:
        try:
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            tables = pd.read_html(io.StringIO(r.text))
            for tbl in tables:
                for col in ("Symbol", "Ticker", "Ticker symbol"):
                    if col in tbl.columns:
                        tickers.update(tbl[col].astype(str).str.replace(".", "-", regex=False).tolist())
                        break
            print(f"  {name}: OK")
        except Exception as e:
            print(f"  {name}: {e}")
    tickers = {t.strip().upper() for t in tickers if t and t.replace("-", "").isalpha()}
    return sorted(tickers)


def download_all(tickers):
    """Download all tickers in batches, return dict of ticker→close Series."""
    all_prices = {}
    n_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"  batch {batch_num}/{n_batches} ({len(chunk)} tickers)", flush=True)
        try:
            df = yf.download(
                " ".join(chunk), start=START, auto_adjust=True,
                progress=False, group_by="ticker", threads=True,
            )
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    close = sub["Close"].dropna()
                    if len(close) >= 250:
                        all_prices[t] = close
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)
    return all_prices


def _irr(cashflows, dates, final_value):
    flows = list(cashflows) + [(dates[-1], final_value)]
    t0 = flows[0][0]
    years = [(d - t0).days / 365.25 for d, _ in flows]
    amounts = [a for _, a in flows]

    def npv(r):
        return sum(a / (1 + r) ** t for a, t in zip(amounts, years))

    lo, hi = -0.99, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return mid


def simulate(price, mode="annual", rsi_threshold=30):
    rsi = _rsi(price, 14) if mode == "rsi" else None
    shares = 0.0
    pending = 0.0
    total_contrib = 0.0
    cashflows = []
    last_year = price.index[0].year - 1
    final_val = 0.0

    for i in range(len(price)):
        date = price.index[i]
        p = float(price.iloc[i])

        if i == 0:
            pending += INITIAL
            total_contrib += INITIAL
            cashflows.append((date, -INITIAL))
            last_year = date.year
        elif date.year > last_year:
            pending += ANNUAL
            total_contrib += ANNUAL
            cashflows.append((date, -ANNUAL))
            last_year = date.year

        if pending > 0:
            deploy = False
            if mode == "annual":
                deploy = True
            elif mode == "rsi":
                if not np.isnan(rsi.iloc[i]) and rsi.iloc[i] < rsi_threshold:
                    deploy = True
                elif date.month == 12 and date.day >= 28:
                    deploy = True
            if deploy:
                shares += pending / p
                pending = 0.0

        final_val = shares * p + pending

    irr_val = _irr(cashflows, list(price.index), final_val)
    return {
        "final_value": round(final_val, 2),
        "total_contributed": round(total_contrib, 2),
        "multiple": round(final_val / total_contrib, 2),
        "irr_pct": round(irr_val * 100, 2),
    }


def main():
    print("Fetching universe...")
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)} tickers")

    print("Downloading prices (in-memory, no file cache)...")
    prices = download_all(tickers)
    print(f"Got data for {len(prices)} tickers")

    VARIANTS = [
        ("DCA Annual",     lambda p: simulate(p, "annual")),
        ("DCA RSI<30 Dip", lambda p: simulate(p, "rsi", 30)),
        ("DCA RSI<25 Dip", lambda p: simulate(p, "rsi", 25)),
    ]

    print("Running DCA variants on all tickers...", flush=True)
    rows = []
    for idx, (ticker, price) in enumerate(prices.items(), 1):
        if idx % 100 == 0:
            print(f"  {idx}/{len(prices)}", flush=True)
        try:
            results = {}
            for vname, fn in VARIANTS:
                results[vname] = fn(price)

            best_name = max(results, key=lambda n: results[n]["irr_pct"])
            best = results[best_name]

            rows.append({
                "ticker": ticker,
                "best_variant": best_name,
                "best_irr": best["irr_pct"],
                "best_multiple": best["multiple"],
                "best_final": best["final_value"],
                "contributed": best["total_contributed"],
                "dca_annual_irr": results["DCA Annual"]["irr_pct"],
                "dca_rsi30_irr": results["DCA RSI<30 Dip"]["irr_pct"],
                "dca_rsi25_irr": results["DCA RSI<25 Dip"]["irr_pct"],
                "dca_annual_mult": results["DCA Annual"]["multiple"],
                "dca_rsi30_mult": results["DCA RSI<30 Dip"]["multiple"],
                "dca_rsi25_mult": results["DCA RSI<25 Dip"]["multiple"],
                "rsi_dip_edge": round(results["DCA RSI<25 Dip"]["irr_pct"] - results["DCA Annual"]["irr_pct"], 2),
            })
        except Exception:
            continue

    rows.sort(key=lambda r: r["best_irr"], reverse=True)
    print(f"Completed {len(rows)} tickers")

    # Aggregate
    variant_wins = {}
    for r in rows:
        variant_wins[r["best_variant"]] = variant_wins.get(r["best_variant"], 0) + 1
    variant_summary = sorted(
        [{"name": n, "count": c, "pct": round(c / len(rows) * 100, 1)}
         for n, c in variant_wins.items()],
        key=lambda x: x["count"], reverse=True
    )

    edges = [r["rsi_dip_edge"] for r in rows]
    edge_positive = sum(1 for e in edges if e > 0)

    summary = {
        "n_tickers": len(rows),
        "variant_wins": variant_summary,
        "mean_rsi25_edge": round(float(np.mean(edges)), 2),
        "median_rsi25_edge": round(float(np.median(edges)), 2),
        "pct_rsi25_wins": round(edge_positive / len(rows) * 100, 1),
        "top_10_winners": rows[:15],
        "top_10_losers": sorted(rows, key=lambda r: r["best_irr"])[:15],
        "biggest_rsi_edge": sorted(rows, key=lambda r: r["rsi_dip_edge"], reverse=True)[:15],
    }

    payload = {"summary": summary, "rows": rows}
    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\nVariant wins:")
    for w in variant_summary:
        print(f"  {w['name']:<20} {w['count']:>4} ({w['pct']}%)")
    print(f"\nRSI<25 Dip edge over DCA Annual:")
    print(f"  Mean:   {np.mean(edges):.2f}% IRR")
    print(f"  Median: {np.median(edges):.2f}% IRR")
    print(f"  Positive for {edge_positive}/{len(rows)} ({edge_positive/len(rows)*100:.0f}%) tickers")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — DCA Bulk Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .stats-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:16px; margin-bottom:16px; }
  .stat { background:#1c2130; border-radius:8px; padding:14px; }
  .stat .label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  .stat .val { font-size:22px; font-weight:600; margin-top:4px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:8px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; cursor:pointer; }
  th:hover { color:var(--ink); }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .badge { display:inline-block; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:500; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
  .grid-3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:20px; }
  .chart-wrap { position:relative; height:220px; }
  input[type="text"] { background:#1c2130; border:1px solid #30363d; color:var(--ink); padding:8px 12px; border-radius:6px; font-size:13px; width:240px; margin-bottom:12px; }
  input[type="text"]:focus { outline:none; border-color:var(--accent); }
  .row-count { color:var(--muted); font-size:12px; margin-left:12px; }
  @media (max-width: 1100px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } .grid-3 { grid-template-columns: 1fr; } .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>DCA Bulk Analysis — $10k/year across the universe</h1>
  <div class="sub">$10,000 initial + $10,000 annually. Three approaches: deploy immediately, wait for RSI&lt;30 dip, wait for RSI&lt;25 dip. Never sells.</div>

  <div class="panel">
    <div class="stats-grid" id="stats"></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">Which DCA variant wins most often?</h2>
      <div class="chart-wrap"><canvas id="wins-chart"></canvas></div>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">RSI&lt;25 dip-buying edge distribution</h2>
      <div class="chart-wrap"><canvas id="edge-chart"></canvas></div>
    </div>
  </div>

  <div class="grid-3">
    <div class="panel">
      <h2 style="margin-top:0">🏆 Top Winners (best IRR)</h2>
      <table><thead><tr><th>Ticker</th><th>Best Variant</th><th>IRR</th><th>Multiple</th></tr></thead>
      <tbody id="winners"></tbody></table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">💀 Top Losers (worst IRR)</h2>
      <table><thead><tr><th>Ticker</th><th>Best Variant</th><th>IRR</th><th>Multiple</th></tr></thead>
      <tbody id="losers"></tbody></table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">📈 Biggest RSI dip-buy edge</h2>
      <table><thead><tr><th>Ticker</th><th>Annual IRR</th><th>RSI25 IRR</th><th>Edge</th></tr></thead>
      <tbody id="edge-list"></tbody></table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">All tickers <span class="row-count" id="row-count"></span></h2>
    <input type="text" id="search" placeholder="Filter by ticker...">
    <table id="all-table">
      <thead><tr>
        <th data-key="ticker">Ticker</th>
        <th data-key="best_variant">Winner</th>
        <th data-key="best_irr">Best IRR</th>
        <th data-key="best_multiple">Multiple</th>
        <th data-key="dca_annual_irr">Annual IRR</th>
        <th data-key="dca_rsi30_irr">RSI30 IRR</th>
        <th data-key="dca_rsi25_irr">RSI25 IRR</th>
        <th data-key="rsi_dip_edge">RSI25 Edge</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const S = DATA.summary;
const VCOLORS = { "DCA Annual": "#58a6ff", "DCA RSI<30 Dip": "#ffd700", "DCA RSI<25 Dip": "#3fb950" };

// Stats
const statsDiv = document.getElementById("stats");
[
  { l: "Tickers Analyzed", v: S.n_tickers },
  { l: "Mean RSI<25 edge (IRR)", v: S.mean_rsi25_edge + "%", g: S.mean_rsi25_edge > 0 },
  { l: "Median RSI<25 edge", v: S.median_rsi25_edge + "%", g: S.median_rsi25_edge > 0 },
  { l: "% where RSI dip wins", v: S.pct_rsi25_wins + "%", g: S.pct_rsi25_wins > 50 },
].forEach(s => {
  statsDiv.insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.l}</div><div class="val ${s.g ? 'pos' : s.g === false ? 'neg' : ''}">${s.v}</div></div>`);
});

// Wins bar chart
new Chart(document.getElementById("wins-chart"), {
  type: "bar",
  data: {
    labels: S.variant_wins.map(w => w.name),
    datasets: [{ data: S.variant_wins.map(w => w.count), backgroundColor: S.variant_wins.map(w => VCOLORS[w.name] || "#888") }],
  },
  options: {
    responsive: true, maintainAspectRatio: false, indexAxis: "y",
    plugins: { legend: { display: false }, tooltip: { callbacks: { label: ctx => ctx.parsed.x + " tickers" } } },
    scales: { x: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" } }, y: { ticks: { color: "#e6edf3" }, grid: { display: false } } },
  },
});

// Edge histogram
const edges = DATA.rows.map(r => r.rsi_dip_edge);
const eMin = -5, eMax = 5, eBins = 20, eStep = (eMax - eMin) / eBins;
const eCounts = new Array(eBins).fill(0);
edges.forEach(e => { const idx = Math.min(eBins - 1, Math.max(0, Math.floor((e - eMin) / eStep))); eCounts[idx]++; });
new Chart(document.getElementById("edge-chart"), {
  type: "bar",
  data: {
    labels: eCounts.map((_, j) => (eMin + j * eStep).toFixed(1) + "%"),
    datasets: [{ data: eCounts, backgroundColor: eCounts.map((_, j) => (eMin + j * eStep) >= 0 ? "#3fb950cc" : "#f85149cc") }],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: { x: { ticks: { color: "#7d8590", maxTicksLimit: 8 }, grid: { display: false } }, y: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" } } },
  },
});

// Top lists
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;
const fillTop = (id, rows, cols) => {
  const tb = document.querySelector(`#${id}`);
  rows.forEach(r => tb.insertAdjacentHTML("beforeend", "<tr>" + cols.map(c => c(r)).join("") + "</tr>"));
};
fillTop("winners", S.top_10_winners, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => `<td><span class="badge" style="background:${VCOLORS[r.best_variant] || '#888'}22;color:${VCOLORS[r.best_variant] || '#888'}">${r.best_variant}</span></td>`,
  r => cell(r.best_irr, "%", true), r => `<td>${r.best_multiple}x</td>`,
]);
fillTop("losers", S.top_10_losers, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => `<td>${r.best_variant}</td>`,
  r => cell(r.best_irr, "%", true), r => `<td>${r.best_multiple}x</td>`,
]);
fillTop("edge-list", S.biggest_rsi_edge, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => cell(r.dca_annual_irr, "%"), r => cell(r.dca_rsi25_irr, "%"),
  r => cell(r.rsi_dip_edge, "%", true),
]);

// All tickers sortable table
let sortKey = "best_irr", sortDesc = true, allRows = DATA.rows;
function render() {
  const filter = document.getElementById("search").value.toLowerCase();
  const filtered = allRows.filter(r => r.ticker.toLowerCase().includes(filter));
  const tbody = document.querySelector("#all-table tbody");
  tbody.innerHTML = "";
  filtered.forEach(r => {
    tbody.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        <td><span class="badge" style="background:${VCOLORS[r.best_variant] || '#888'}22;color:${VCOLORS[r.best_variant] || '#888'}">${r.best_variant}</span></td>
        ${cell(r.best_irr, "%", true)}
        <td>${r.best_multiple}x</td>
        <td>${r.dca_annual_irr}%</td>
        <td>${r.dca_rsi30_irr}%</td>
        <td>${r.dca_rsi25_irr}%</td>
        ${cell(r.rsi_dip_edge, "%", true)}
      </tr>`);
  });
  document.getElementById("row-count").textContent = filtered.length + " of " + allRows.length;
}
document.querySelectorAll("#all-table th").forEach(th => {
  th.addEventListener("click", () => {
    const k = th.dataset.key;
    if (sortKey === k) sortDesc = !sortDesc; else { sortKey = k; sortDesc = true; }
    allRows.sort((a, b) => typeof a[k] === "string" ? (sortDesc ? b[k].localeCompare(a[k]) : a[k].localeCompare(b[k])) : (sortDesc ? b[k] - a[k] : a[k] - b[k]));
    render();
  });
});
document.getElementById("search").addEventListener("input", render);
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
