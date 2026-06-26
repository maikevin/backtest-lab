"""For each ticker, run all strategies and pick the winner.

Outputs an HTML report with:
  - Searchable/sortable table: ticker → best strategy, Sharpe, return
  - Strategy popularity: how many tickers each strategy "wins" on
  - Heatmap-style summary: which strategies cluster together
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from engine import (
    backtest, pos_buy_hold, pos_sma_crossover, pos_rsi_mean_reversion,
    pos_bollinger, pos_rsi2_connors,
)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "daily")
OUT = os.path.join(os.path.dirname(__file__), "per_ticker_report.html")

STRATEGIES = {
    "Buy & Hold":     lambda p: pos_buy_hold(p),
    "SMA 50/200":     lambda p: pos_sma_crossover(p, 50, 200),
    "SMA 20/50":      lambda p: pos_sma_crossover(p, 20, 50),
    "RSI 14":         lambda p: pos_rsi_mean_reversion(p, 14, 30, 70),
    "Bollinger 20/2": lambda p: pos_bollinger(p, 20, 2.0),
    "RSI(2) Connors": lambda p: pos_rsi2_connors(p, 2, 200, 10, 70),
}


def load_all_prices():
    out = {}
    for path in glob.glob(os.path.join(CACHE_DIR, "*.pkl")):
        ticker = os.path.basename(path).replace(".pkl", "")
        try:
            df = pd.read_pickle(path)
            close = df["Close"].dropna() if "Close" in df.columns else None
            if close is not None and len(close) >= 250:
                out[ticker] = close
        except Exception:
            continue
    return out


def main():
    print("Loading prices...")
    prices = load_all_prices()
    print(f"Loaded {len(prices)} tickers")

    rows = []
    for i, (ticker, price) in enumerate(prices.items(), 1):
        if i % 100 == 0:
            print(f"  {i}/{len(prices)}")
        ticker_results = {}
        for name, builder in STRATEGIES.items():
            try:
                pos = builder(price)
                res = backtest(price, pos)
                ticker_results[name] = res
            except Exception:
                continue

        if not ticker_results:
            continue

        winner_name = max(ticker_results, key=lambda n: ticker_results[n]["sharpe"])
        winner = ticker_results[winner_name]
        bh = ticker_results.get("Buy & Hold", {"sharpe": 0, "total_return_pct": 0})

        rows.append({
            "ticker": ticker,
            "winner": winner_name,
            "winner_sharpe": round(winner["sharpe"], 2),
            "winner_return_pct": round(winner["total_return_pct"], 1),
            "winner_max_dd_pct": round(winner["max_dd_pct"], 1),
            "winner_trades": winner["trades"],
            "bh_sharpe": round(bh["sharpe"], 2),
            "bh_return_pct": round(bh["total_return_pct"], 1),
            "edge_vs_bh": round(winner["sharpe"] - bh["sharpe"], 2),
            "all_sharpes": {n: round(r["sharpe"], 2) for n, r in ticker_results.items()},
        })

    rows.sort(key=lambda r: r["winner_sharpe"], reverse=True)

    # Aggregate winner counts
    winner_counts = {}
    for r in rows:
        winner_counts[r["winner"]] = winner_counts.get(r["winner"], 0) + 1
    winner_summary = sorted(
        [{"name": n, "count": c, "pct": round(c / len(rows) * 100, 1)}
         for n, c in winner_counts.items()],
        key=lambda x: x["count"], reverse=True
    )

    # Average Sharpe per strategy across all tickers
    strategy_avg = {}
    for name in STRATEGIES:
        sharpes = [r["all_sharpes"].get(name, 0) for r in rows if name in r["all_sharpes"]]
        if sharpes:
            strategy_avg[name] = {
                "name": name,
                "mean_sharpe": round(float(np.mean(sharpes)), 2),
                "median_sharpe": round(float(np.median(sharpes)), 2),
                "wins": winner_counts.get(name, 0),
            }
    strategy_avg_list = sorted(strategy_avg.values(), key=lambda x: x["wins"], reverse=True)

    payload = {
        "n_tickers": len(rows),
        "winner_summary": winner_summary,
        "strategy_avg": strategy_avg_list,
        "rows": rows,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    print(f"\nWinner counts:")
    for w in winner_summary:
        print(f"  {w['name']:<18} {w['count']:>4} ({w['pct']}%)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Per-Ticker Winners</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:24px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:8px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; cursor:pointer; user-select:none; }
  th:hover { color:var(--ink); }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .badge { display:inline-block; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:500; }
  .chart-wrap { position:relative; height:240px; }
  input[type="text"] { background:#1c2130; border:1px solid #30363d; color:var(--ink); padding:8px 12px; border-radius:6px; font-size:13px; width:240px; margin-bottom:12px; }
  input[type="text"]:focus { outline:none; border-color:var(--accent); }
  .row-count { color:var(--muted); font-size:12px; margin-left:12px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>Per-Ticker Winners</h1>
  <div class="sub" id="sub"></div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">Strategy popularity — winners by ticker count</h2>
      <div class="chart-wrap"><canvas id="winner-chart"></canvas></div>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">Strategy summary</h2>
      <table id="strategy-summary">
        <thead><tr><th>Strategy</th><th>Wins</th><th>Mean Sharpe</th><th>Median Sharpe</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Per-ticker results <span class="row-count" id="row-count"></span></h2>
    <input type="text" id="search" placeholder="Filter by ticker or strategy...">
    <table id="ticker-table">
      <thead><tr>
        <th data-key="ticker">Ticker</th>
        <th data-key="winner">Winning Strategy</th>
        <th data-key="winner_sharpe">Sharpe</th>
        <th data-key="winner_return_pct">Return</th>
        <th data-key="winner_max_dd_pct">Max DD</th>
        <th data-key="winner_trades">Trades</th>
        <th data-key="bh_sharpe">B&H Sharpe</th>
        <th data-key="edge_vs_bh">Edge</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const COLORS = {
  "Buy & Hold":     "#58a6ff",
  "SMA 50/200":     "#3fb950",
  "SMA 20/50":      "#f0883e",
  "RSI 14":         "#bc8cff",
  "Bollinger 20/2": "#f85149",
  "RSI(2) Connors": "#ffd700",
};

document.getElementById("sub").textContent =
  `${DATA.n_tickers} tickers analyzed • daily bars since 2010 • each ticker's "winner" is the strategy with highest Sharpe`;

// Winner popularity bar chart
new Chart(document.getElementById("winner-chart"), {
  type: "bar",
  data: {
    labels: DATA.winner_summary.map(w => w.name),
    datasets: [{
      data: DATA.winner_summary.map(w => w.count),
      backgroundColor: DATA.winner_summary.map(w => COLORS[w.name] || "#888"),
      borderWidth: 0,
    }],
  },
  options: {
    responsive: true, maintainAspectRatio: false, indexAxis: "y",
    plugins: {
      legend: { display: false },
      tooltip: { callbacks: { label: ctx => ctx.parsed.x + " tickers (" + DATA.winner_summary[ctx.dataIndex].pct + "%)" } },
    },
    scales: {
      x: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#e6edf3" }, grid: { display: false } },
    },
  },
});

// Strategy summary table
const stratBody = document.querySelector("#strategy-summary tbody");
DATA.strategy_avg.forEach(s => {
  stratBody.insertAdjacentHTML("beforeend",
    `<tr>
      <td><span style="color:${COLORS[s.name] || '#888'}">●</span> ${s.name}</td>
      <td>${s.wins}</td>
      <td class="${s.mean_sharpe >= 0 ? 'pos' : 'neg'}">${s.mean_sharpe.toFixed(2)}</td>
      <td class="${s.median_sharpe >= 0 ? 'pos' : 'neg'}">${s.median_sharpe.toFixed(2)}</td>
    </tr>`);
});

// Per-ticker table
let currentRows = DATA.rows;
let sortKey = "winner_sharpe";
let sortDesc = true;

function render() {
  const tbody = document.querySelector("#ticker-table tbody");
  tbody.innerHTML = "";
  const filter = document.getElementById("search").value.toLowerCase();
  const filtered = currentRows.filter(r =>
    r.ticker.toLowerCase().includes(filter) || r.winner.toLowerCase().includes(filter));

  filtered.forEach(r => {
    tbody.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        <td><span class="badge" style="background:${COLORS[r.winner] || '#888'}22;color:${COLORS[r.winner] || '#888'}">${r.winner}</span></td>
        <td class="${r.winner_sharpe >= 0 ? 'pos' : 'neg'}">${r.winner_sharpe.toFixed(2)}</td>
        <td class="${r.winner_return_pct >= 0 ? 'pos' : 'neg'}">${r.winner_return_pct.toFixed(1)}%</td>
        <td class="neg">${r.winner_max_dd_pct.toFixed(1)}%</td>
        <td>${r.winner_trades}</td>
        <td>${r.bh_sharpe.toFixed(2)}</td>
        <td class="${r.edge_vs_bh >= 0 ? 'pos' : 'neg'}">${r.edge_vs_bh >= 0 ? '+' : ''}${r.edge_vs_bh.toFixed(2)}</td>
      </tr>`);
  });
  document.getElementById("row-count").textContent = filtered.length + " of " + currentRows.length;
}

function sortBy(key) {
  if (sortKey === key) sortDesc = !sortDesc;
  else { sortKey = key; sortDesc = true; }
  currentRows.sort((a, b) => {
    let av = a[key], bv = b[key];
    if (typeof av === "string") return sortDesc ? bv.localeCompare(av) : av.localeCompare(bv);
    return sortDesc ? bv - av : av - bv;
  });
  render();
}

document.querySelectorAll("#ticker-table th").forEach(th => {
  th.addEventListener("click", () => sortBy(th.dataset.key));
});
document.getElementById("search").addEventListener("input", render);
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
