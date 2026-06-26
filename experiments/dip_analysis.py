"""Analyze how the universe behaved during the 2024 dip.

Window: SPY peak 2024-07-16 → trough 2024-08-05 → recovery 2024-09-19.

For each ticker:
  - Drawdown during the dip period
  - Recovery speed (days to new high post-trough)
  - Did RSI/SMA indicators give useful signals?
  - Who crashed hardest? Who recovered fastest?
"""
import io
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from engine import _rsi

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "dip_report.html")
START = "2024-01-01"
END = "2025-01-31"
PEAK = pd.Timestamp("2024-07-16")
TROUGH = pd.Timestamp("2024-08-05")
RECOVERY_TARGET = pd.Timestamp("2024-09-19")
BATCH_SIZE = 50


def fetch_universe():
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
            print(f"  {name}: OK", flush=True)
        except Exception as e:
            print(f"  {name}: {e}", flush=True)
    return sorted({t.strip().upper() for t in tickers if t and t.replace("-", "").isalpha()})


def download_all(tickers):
    all_prices = {}
    n_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        print(f"  batch {i // BATCH_SIZE + 1}/{n_batches} ({len(chunk)} tickers)", flush=True)
        try:
            df = yf.download(
                " ".join(chunk), start=START, end=END, auto_adjust=True,
                progress=False, group_by="ticker", threads=True,
            )
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 100:
                        all_prices[t] = sub
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return all_prices


def analyze_ticker(ticker, df):
    close = df["Close"]
    dates = close.index

    # Prices at key dates (nearest available)
    def nearest(target):
        idx = dates.searchsorted(target)
        if idx >= len(dates):
            idx = len(dates) - 1
        return close.iloc[idx], dates[idx]

    peak_px, peak_d = nearest(PEAK)
    trough_px, trough_d = nearest(TROUGH)
    rec_target_px, rec_target_d = nearest(RECOVERY_TARGET)

    if peak_px <= 0:
        return None

    dip_dd = (trough_px / peak_px - 1) * 100

    # How long to recover to the pre-dip peak price?
    post_trough = close[trough_d:]
    recovered_mask = post_trough >= peak_px
    if recovered_mask.any():
        rec_date = post_trough[recovered_mask].index[0]
        days_to_recover = (rec_date - trough_d).days
        recovered = True
    else:
        rec_date = None
        days_to_recover = None
        recovered = False

    # Current price relative to pre-dip peak
    current_px = close.iloc[-1]
    current_vs_peak = (current_px / peak_px - 1) * 100

    # Did RSI signal oversold at the trough?
    rsi = _rsi(close, 14)
    rsi_at_trough = float(rsi.loc[trough_d]) if trough_d in rsi.index else None
    rsi_signaled = rsi_at_trough is not None and rsi_at_trough < 30

    # Did the 50-day SMA cross below during the dip?
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    # Bearish cross between peak and trough
    peak_to_trough = (dates >= peak_d) & (dates <= trough_d)
    pt_window = close[peak_to_trough]
    pt_sma20 = sma20[peak_to_trough]
    pt_sma50 = sma50[peak_to_trough]
    bearish_cross = False
    if len(pt_sma20) > 1:
        diff = pt_sma20 - pt_sma50
        if (diff.iloc[0] > 0) and (diff.iloc[-1] < 0):
            bearish_cross = True

    return {
        "ticker": ticker,
        "peak_date": peak_d.strftime("%Y-%m-%d"),
        "peak_price": round(float(peak_px), 2),
        "trough_date": trough_d.strftime("%Y-%m-%d"),
        "trough_price": round(float(trough_px), 2),
        "dip_dd_pct": round(float(dip_dd), 2),
        "days_to_recover": days_to_recover,
        "recovered": recovered,
        "current_price": round(float(current_px), 2),
        "current_vs_peak_pct": round(float(current_vs_peak), 2),
        "rsi_at_trough": round(float(rsi_at_trough), 1) if rsi_at_trough is not None else None,
        "rsi_oversold_signal": rsi_signaled,
        "bearish_sma_cross_during_dip": bearish_cross,
    }


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)} tickers", flush=True)

    print("Downloading 2024 data...", flush=True)
    prices = download_all(tickers)
    print(f"Got data for {len(prices)} tickers", flush=True)

    print("Analyzing dip behavior...", flush=True)
    rows = []
    for ticker, df in prices.items():
        try:
            r = analyze_ticker(ticker, df)
            if r is not None:
                rows.append(r)
        except Exception:
            continue

    print(f"Analyzed {len(rows)} tickers", flush=True)

    rows.sort(key=lambda r: r["dip_dd_pct"])  # worst drawdowns first

    # Aggregate
    dips = np.array([r["dip_dd_pct"] for r in rows])
    recoveries = [r["days_to_recover"] for r in rows if r["recovered"]]
    not_recovered = sum(1 for r in rows if not r["recovered"])
    crashed_20 = sum(1 for r in rows if r["dip_dd_pct"] <= -20)
    crashed_10 = sum(1 for r in rows if r["dip_dd_pct"] <= -10)

    rsi_signaled = sum(1 for r in rows if r["rsi_oversold_signal"])
    sma_signaled = sum(1 for r in rows if r["bearish_sma_cross_during_dip"])

    # Rsi signal vs actual outcome: did RSI<30 predict fast recovery or deep damage?
    rsi_group_dd = [r["dip_dd_pct"] for r in rows if r["rsi_oversold_signal"]]
    non_rsi_dd = [r["dip_dd_pct"] for r in rows if not r["rsi_oversold_signal"]]

    summary = {
        "n_tickers": len(rows),
        "peak": PEAK.strftime("%Y-%m-%d"),
        "trough": TROUGH.strftime("%Y-%m-%d"),
        "spy_dip_pct": -8.4,
        "mean_dip_pct": round(float(dips.mean()), 2),
        "median_dip_pct": round(float(np.median(dips)), 2),
        "worst_dip_pct": round(float(dips.min()), 2),
        "pct_crashed_10": round(crashed_10 / len(rows) * 100, 1),
        "pct_crashed_20": round(crashed_20 / len(rows) * 100, 1),
        "median_days_to_recover": int(np.median(recoveries)) if recoveries else None,
        "pct_recovered": round((len(rows) - not_recovered) / len(rows) * 100, 1),
        "pct_rsi_signaled": round(rsi_signaled / len(rows) * 100, 1),
        "pct_sma_cross": round(sma_signaled / len(rows) * 100, 1),
        "mean_dd_rsi_signaled": round(float(np.mean(rsi_group_dd)), 2) if rsi_group_dd else None,
        "mean_dd_no_rsi_signal": round(float(np.mean(non_rsi_dd)), 2) if non_rsi_dd else None,
    }

    worst_hit = rows[:20]
    best_held = sorted(rows, key=lambda r: r["dip_dd_pct"], reverse=True)[:20]
    fastest_recovery = sorted(
        [r for r in rows if r["recovered"]],
        key=lambda r: r["days_to_recover"]
    )[:20]
    still_not_recovered = sorted(
        [r for r in rows if not r["recovered"]],
        key=lambda r: r["current_vs_peak_pct"]
    )[:20]

    payload = {
        "summary": summary,
        "worst_hit": worst_hit,
        "best_held": best_held,
        "fastest_recovery": fastest_recovery,
        "still_not_recovered": still_not_recovered,
        "rows": rows,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    print(f"\n--- Summary ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — 2024 Dip Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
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
  th, td { text-align:right; padding:8px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; cursor:pointer; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:260px; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
  input[type="text"] { background:#1c2130; border:1px solid #30363d; color:var(--ink); padding:8px 12px; border-radius:6px; width:240px; margin-bottom:12px; }
  .row-count { color:var(--muted); font-size:12px; margin-left:12px; }
  @media (max-width: 1000px) { .grid-2 { grid-template-columns: 1fr; } .stats-grid { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
  <h1>2024 Dip Analysis — July 16 → August 5 (SPY −8.4%)</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <div class="stats-grid" id="stats"></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Drawdown distribution across the universe</h2>
    <div class="chart-wrap" style="height:300px"><canvas id="hist"></canvas></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">💀 Hardest Hit</h2>
      <table><thead><tr><th>Ticker</th><th>Drawdown</th><th>RSI@Trough</th><th>Days to Recover</th></tr></thead>
      <tbody id="worst"></tbody></table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">🛡️ Held Up Best</h2>
      <table><thead><tr><th>Ticker</th><th>Drawdown</th><th>RSI@Trough</th><th>Days to Recover</th></tr></thead>
      <tbody id="best"></tbody></table>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">⚡ Fastest Recovery</h2>
      <table><thead><tr><th>Ticker</th><th>Drawdown</th><th>Days to Recover</th></tr></thead>
      <tbody id="fast"></tbody></table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">⏳ Still Underwater (as of data end)</h2>
      <table><thead><tr><th>Ticker</th><th>Drawdown</th><th>Now vs Peak</th></tr></thead>
      <tbody id="under"></tbody></table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">All tickers <span class="row-count" id="row-count"></span></h2>
    <input type="text" id="search" placeholder="Filter by ticker...">
    <table id="all-table">
      <thead><tr>
        <th data-key="ticker">Ticker</th>
        <th data-key="dip_dd_pct">Dip Drawdown</th>
        <th data-key="rsi_at_trough">RSI@Trough</th>
        <th data-key="days_to_recover">Days to Recover</th>
        <th data-key="current_vs_peak_pct">Now vs Peak</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const S = DATA.summary;

document.getElementById("sub").textContent = `${S.n_tickers} tickers analyzed • window: ${S.peak} (peak) → ${S.trough} (trough)`;

const statsDiv = document.getElementById("stats");
[
  { l: "Tickers", v: S.n_tickers },
  { l: "Mean Drawdown", v: S.mean_dip_pct + "%", bad: true },
  { l: "Median Drawdown", v: S.median_dip_pct + "%", bad: true },
  { l: "Worst Drawdown", v: S.worst_dip_pct + "%", bad: true },
  { l: "% Crashed >10%", v: S.pct_crashed_10 + "%" },
  { l: "% Crashed >20%", v: S.pct_crashed_20 + "%" },
  { l: "Median Days to Recover", v: S.median_days_to_recover ?? "—" },
  { l: "% Recovered", v: S.pct_recovered + "%", good: S.pct_recovered > 50 },
  { l: "% RSI Oversold at Trough", v: S.pct_rsi_signaled + "%" },
  { l: "% Bearish SMA Cross", v: S.pct_sma_cross + "%" },
  { l: "Mean DD when RSI<30", v: (S.mean_dd_rsi_signaled ?? "—") + "%" },
  { l: "Mean DD no RSI signal", v: (S.mean_dd_no_rsi_signal ?? "—") + "%" },
].forEach(s => {
  const cls = s.good ? "pos" : s.bad ? "neg" : "";
  statsDiv.insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.l}</div><div class="val ${cls}">${s.v}</div></div>`);
});

// Histogram
const dds = DATA.rows.map(r => r.dip_dd_pct);
const bins = [-60, -50, -40, -30, -25, -20, -15, -10, -5, 0, 5, 20];
const labels = ["≤-50%","-50 to -40%","-40 to -30%","-30 to -25%","-25 to -20%","-20 to -15%","-15 to -10%","-10 to -5%","-5 to 0%","0 to 5%","≥5%"];
const counts = new Array(labels.length).fill(0);
dds.forEach(v => {
  for (let i = 0; i < bins.length - 1; i++) {
    if (v >= bins[i] && v < bins[i+1]) { counts[i]++; break; }
  }
});
new Chart(document.getElementById("hist"), {
  type: "bar",
  data: {
    labels,
    datasets: [{ data: counts, backgroundColor: labels.map((_, i) => i <= 6 ? "#f85149cc" : i <= 8 ? "#f0883ecc" : "#3fb950cc") }],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { display: false }, tooltip: { callbacks: { label: ctx => ctx.parsed.y + " tickers" } } },
    scales: {
      x: { ticks: { color: "#7d8590", maxRotation: 30 }, grid: { display: false } },
      y: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" }, title: { display: true, text: "# tickers", color: "#7d8590" } },
    },
  },
});

// Top lists
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;
const fill = (id, rows, cols) => {
  const tb = document.getElementById(id);
  rows.forEach(r => tb.insertAdjacentHTML("beforeend", "<tr>" + cols.map(c => c(r)).join("") + "</tr>"));
};
fill("worst", DATA.worst_hit, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => cell(r.dip_dd_pct, "%", true),
  r => `<td>${r.rsi_at_trough ?? "—"}</td>`,
  r => `<td>${r.days_to_recover ?? "—"}</td>`,
]);
fill("best", DATA.best_held, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => cell(r.dip_dd_pct, "%", true),
  r => `<td>${r.rsi_at_trough ?? "—"}</td>`,
  r => `<td>${r.days_to_recover ?? "—"}</td>`,
]);
fill("fast", DATA.fastest_recovery, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => cell(r.dip_dd_pct, "%", true),
  r => `<td>${r.days_to_recover}</td>`,
]);
fill("under", DATA.still_not_recovered, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => cell(r.dip_dd_pct, "%", true),
  r => cell(r.current_vs_peak_pct, "%", true),
]);

// All tickers
let sortKey = "dip_dd_pct", sortDesc = false, allRows = DATA.rows;
function render() {
  const filter = document.getElementById("search").value.toLowerCase();
  const filtered = allRows.filter(r => r.ticker.toLowerCase().includes(filter));
  const tbody = document.querySelector("#all-table tbody");
  tbody.innerHTML = "";
  filtered.forEach(r => {
    tbody.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        ${cell(r.dip_dd_pct, "%", true)}
        <td>${r.rsi_at_trough ?? "—"}</td>
        <td>${r.days_to_recover ?? "not yet"}</td>
        ${cell(r.current_vs_peak_pct, "%", true)}
      </tr>`);
  });
  document.getElementById("row-count").textContent = filtered.length + " of " + allRows.length;
}
document.querySelectorAll("#all-table th").forEach(th => {
  th.addEventListener("click", () => {
    const k = th.dataset.key;
    if (sortKey === k) sortDesc = !sortDesc; else { sortKey = k; sortDesc = true; }
    allRows.sort((a, b) => {
      const av = a[k], bv = b[k];
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === "string") return sortDesc ? bv.localeCompare(av) : av.localeCompare(bv);
      return sortDesc ? bv - av : av - bv;
    });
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
