"""Run all daily strategies across the universe and emit a comparison HTML report.

First run downloads ~15 years of daily bars for ~1000 tickers (15-25 min).
Subsequent runs read from parquet cache (~seconds).
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from universe import fetch_universe
from engine import (
    backtest, pos_buy_hold, pos_sma_crossover, pos_rsi_mean_reversion,
    pos_bollinger, pos_rsi2_connors,
)

warnings.filterwarnings("ignore")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "daily")
os.makedirs(CACHE_DIR, exist_ok=True)
OUT = os.path.join(os.path.dirname(__file__), "bulk_report.html")
START = "2010-01-01"
BATCH_SIZE = 50


STRATEGIES = {
    "Buy & Hold":     lambda p: pos_buy_hold(p),
    "SMA 50/200":     lambda p: pos_sma_crossover(p, 50, 200),
    "SMA 20/50":      lambda p: pos_sma_crossover(p, 20, 50),
    "RSI 14 (30/70)": lambda p: pos_rsi_mean_reversion(p, 14, 30, 70),
    "Bollinger 20/2": lambda p: pos_bollinger(p, 20, 2.0),
    "RSI(2) Connors": lambda p: pos_rsi2_connors(p, 2, 200, 10, 70),
}


def load_or_download(ticker):
    path = os.path.join(CACHE_DIR, f"{ticker}.pkl")
    if os.path.exists(path):
        try:
            return pd.read_pickle(path)["Close"]
        except Exception:
            pass
    return None


def download_batch(tickers):
    """Download a batch in one yfinance call and split into per-ticker pickle."""
    df = yf.download(
        " ".join(tickers), start=START, auto_adjust=True,
        progress=False, group_by="ticker", threads=True,
    )
    for t in tickers:
        try:
            sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            sub = sub.dropna(subset=["Close"])
            if len(sub) < 250:
                continue
            sub.to_pickle(os.path.join(CACHE_DIR, f"{t}.pkl"))
        except Exception:
            continue


def get_prices(tickers):
    missing = [t for t in tickers if not os.path.exists(os.path.join(CACHE_DIR, f"{t}.pkl"))]
    if missing:
        print(f"Downloading {len(missing)} missing tickers in batches of {BATCH_SIZE}...")
        for i in range(0, len(missing), BATCH_SIZE):
            chunk = missing[i:i + BATCH_SIZE]
            print(f"  batch {i // BATCH_SIZE + 1}/{(len(missing) + BATCH_SIZE - 1) // BATCH_SIZE} ({len(chunk)} tickers)")
            download_batch(chunk)
            time.sleep(1)

    prices = {}
    for t in tickers:
        s = load_or_download(t)
        if s is not None and len(s) >= 250:
            prices[t] = s
    return prices


def run_strategy(name: str, builder, prices: "dict[str, pd.Series]") -> list:
    rows = []
    for ticker, price in prices.items():
        try:
            pos = builder(price)
            res = backtest(price, pos)
            if res["trades"] == 0 and name != "Buy & Hold":
                continue
            rows.append({
                "ticker": ticker,
                "total_return_pct": res["total_return_pct"],
                "sharpe": res["sharpe"],
                "max_dd_pct": res["max_dd_pct"],
                "trades": res["trades"],
            })
        except Exception:
            continue
    return rows


def aggregate(name, rows, bh_sharpe_by_ticker):
    sharpes = np.array([r["sharpe"] for r in rows])
    returns = np.array([r["total_return_pct"] for r in rows])
    beat_bh = sum(1 for r in rows if r["sharpe"] > bh_sharpe_by_ticker.get(r["ticker"], 0))
    top = sorted(rows, key=lambda r: r["sharpe"], reverse=True)[:10]
    return {
        "name": name,
        "n_tickers": len(rows),
        "mean_sharpe": round(float(sharpes.mean()), 3) if len(sharpes) else 0,
        "median_sharpe": round(float(np.median(sharpes)), 3) if len(sharpes) else 0,
        "pct_positive_sharpe": round(float((sharpes > 0).mean() * 100), 1) if len(sharpes) else 0,
        "pct_beat_buyhold": round(beat_bh / len(rows) * 100, 1) if rows else 0,
        "mean_return_pct": round(float(returns.mean()), 2) if len(returns) else 0,
        "sharpe_distribution": [round(float(s), 2) for s in sharpes],
        "top_10": [{"ticker": r["ticker"], "sharpe": round(r["sharpe"], 2),
                    "return_pct": round(r["total_return_pct"], 1)} for r in top],
    }


def main():
    print("Fetching universe...")
    universe = fetch_universe()
    print(f"Universe: {len(universe)} tickers")

    print("Loading price data...")
    prices = get_prices(universe)
    print(f"Usable tickers (≥250 bars): {len(prices)}")

    print("Running strategies...")
    bh_rows = run_strategy("Buy & Hold", STRATEGIES["Buy & Hold"], prices)
    bh_lookup = {r["ticker"]: r["sharpe"] for r in bh_rows}

    results = []
    for name, builder in STRATEGIES.items():
        print(f"  {name}...")
        rows = bh_rows if name == "Buy & Hold" else run_strategy(name, builder, prices)
        results.append(aggregate(name, rows, bh_lookup))

    results.sort(key=lambda r: r["mean_sharpe"], reverse=True)

    payload = {
        "universe_size": len(prices),
        "start": START,
        "end": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "results": results,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Universe Comparison</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:24px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:10px 12px; border-bottom:1px solid #21262d; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .rank { display:inline-block; width:24px; height:24px; line-height:24px; text-align:center; border-radius:50%; background:#21262d; color:var(--ink); font-size:12px; margin-right:8px; }
  .rank.gold { background:#f0b429; color:#000; }
  .rank.silver { background:#a8b3bd; color:#000; }
  .rank.bronze { background:#cd7f32; color:#000; }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
  .strat-card h3 { margin:0 0 12px; font-size:14px; }
  .strat-card .meta { color:var(--muted); font-size:12px; margin-bottom:12px; }
  .chart-wrap { position:relative; height:180px; margin-bottom:12px; }
  .top10 { font-size:12px; }
  .top10 td { padding:4px 8px; border-bottom:1px solid #21262d; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>Backtest Lab — Universe Comparison</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">Leaderboard — ranked by mean Sharpe across all tickers</h2>
    <table id="leaderboard">
      <thead><tr>
        <th>Rank</th><th>Strategy</th><th>Tickers</th>
        <th>Mean Sharpe</th><th>Median Sharpe</th>
        <th>% Positive</th><th>% Beat B&H</th><th>Mean Return</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="grid" id="strat-grid"></div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#ffd700"];

document.getElementById("sub").textContent =
  `${DATA.universe_size} tickers • daily bars • ${DATA.start} → ${DATA.end} • $10,000 starting capital`;

const cell = (v, suffix="", colorize=false) => {
  const cls = colorize ? (v >= 0 ? "pos" : "neg") : "";
  return `<td class="${cls}">${v}${suffix}</td>`;
};

const lbBody = document.querySelector("#leaderboard tbody");
DATA.results.forEach((r, i) => {
  const rankCls = i === 0 ? "rank gold" : i === 1 ? "rank silver" : i === 2 ? "rank bronze" : "rank";
  lbBody.insertAdjacentHTML("beforeend",
    `<tr>
      <td><span class="${rankCls}">${i + 1}</span></td>
      <td>${r.name}</td>
      <td>${r.n_tickers}</td>
      ${cell(r.mean_sharpe.toFixed(2), "", true)}
      ${cell(r.median_sharpe.toFixed(2), "", true)}
      ${cell(r.pct_positive_sharpe, "%")}
      ${cell(r.pct_beat_buyhold, "%")}
      ${cell(r.mean_return_pct.toFixed(1), "%", true)}
    </tr>`);
});

const grid = document.getElementById("strat-grid");
DATA.results.forEach((r, i) => {
  const card = document.createElement("div");
  card.className = "panel strat-card";
  card.innerHTML = `
    <h3 style="color:${COLORS[i % COLORS.length]}">${r.name}</h3>
    <div class="meta">Sharpe distribution across ${r.n_tickers} tickers</div>
    <div class="chart-wrap"><canvas id="hist-${i}"></canvas></div>
    <div style="margin-top:8px;font-size:12px;color:var(--muted)">Top 10 by Sharpe:</div>
    <table class="top10"><tbody>
      ${r.top_10.map(t => `<tr><td>${t.ticker}</td><td>${t.sharpe}</td><td class="${t.return_pct >= 0 ? 'pos' : 'neg'}">${t.return_pct}%</td></tr>`).join("")}
    </tbody></table>
  `;
  grid.appendChild(card);

  // Histogram of sharpe distribution
  const dist = r.sharpe_distribution;
  const min = -3, max = 5, bins = 20;
  const step = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  dist.forEach(v => {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((v - min) / step)));
    counts[idx]++;
  });
  const labels = counts.map((_, j) => (min + j * step).toFixed(1));

  new Chart(document.getElementById(`hist-${i}`), {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: counts,
        backgroundColor: COLORS[i % COLORS.length] + "cc",
        borderColor: COLORS[i % COLORS.length],
        borderWidth: 1,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#7d8590", maxTicksLimit: 8 }, grid: { display: false } },
        y: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" } },
      },
    },
  });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
