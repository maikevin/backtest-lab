"""Run all strategies on one or more specific tickers and emit an HTML report.

Usage: python single_ticker.py RIO BHP
"""
import json
import os
import sys

import pandas as pd
import yfinance as yf

from engine import (
    backtest, pos_buy_hold, pos_sma_crossover, pos_rsi_mean_reversion,
    pos_bollinger, pos_rsi2_connors,
)

OUT = os.path.join(os.path.dirname(__file__), "single_ticker_report.html")
START = "2010-01-01"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "daily")
os.makedirs(CACHE_DIR, exist_ok=True)

STRATEGIES = {
    "Buy & Hold":     lambda p: pos_buy_hold(p),
    "SMA 50/200":     lambda p: pos_sma_crossover(p, 50, 200),
    "SMA 20/50":      lambda p: pos_sma_crossover(p, 20, 50),
    "RSI 14":         lambda p: pos_rsi_mean_reversion(p, 14, 30, 70),
    "Bollinger 20/2": lambda p: pos_bollinger(p, 20, 2.0),
    "RSI(2) Connors": lambda p: pos_rsi2_connors(p, 2, 200, 10, 70),
}


def get_price(ticker):
    path = os.path.join(CACHE_DIR, f"{ticker}.pkl")
    if os.path.exists(path):
        df = pd.read_pickle(path)
    else:
        print(f"  downloading {ticker}...")
        df = yf.download(ticker, start=START, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.to_pickle(path)
    return df["Close"].dropna()


def run_ticker(ticker):
    print(f"Analyzing {ticker}...")
    price = get_price(ticker)
    print(f"  {len(price)} bars from {price.index[0].date()} to {price.index[-1].date()}")
    dates = [d.strftime("%Y-%m-%d") for d in price.index]

    strategies = []
    for name, builder in STRATEGIES.items():
        try:
            pos = builder(price)
            res = backtest(price, pos)
            equity = res["equity"]
            strategies.append({
                "name": name,
                "stats": {
                    "total_return_pct": round(res["total_return_pct"], 2),
                    "sharpe": round(res["sharpe"], 2),
                    "max_dd_pct": round(res["max_dd_pct"], 2),
                    "win_rate_pct": round(res["win_rate_pct"], 1),
                    "trades": res["trades"],
                },
                "equity": [round(float(v), 2) for v in equity.values],
            })
        except Exception as e:
            print(f"  {name} failed: {e}")

    return {
        "ticker": ticker,
        "start": dates[0],
        "end": dates[-1],
        "dates": dates,
        "strategies": strategies,
    }


def main():
    tickers = sys.argv[1:] or ["RIO", "BHP"]
    payload = {"tickers": [run_ticker(t) for t in tickers]}

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Per Ticker</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 20px; font-size:22px; }
  h2 { margin:0 0 4px; font-size:18px; }
  .meta { color:var(--muted); font-size:12px; margin-bottom:16px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:24px; }
  .chart-wrap { position:relative; height:380px; margin-bottom:16px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:10px 12px; border-bottom:1px solid #21262d; font-size:13px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .winner { background:#1a2f1a; }
</style>
</head>
<body>
  <h1>Backtest Lab — Single Ticker Analysis</h1>
  <div id="container"></div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#ffd700"];

const cell = (v, suffix="", colorize=false) => {
  const cls = colorize ? (v >= 0 ? "pos" : "neg") : "";
  return `<td class="${cls}">${v}${suffix}</td>`;
};

const container = document.getElementById("container");

DATA.tickers.forEach((ticker, tIdx) => {
  // Find winner by Sharpe
  const winnerIdx = ticker.strategies.reduce((best, s, i, arr) =>
    s.stats.sharpe > arr[best].stats.sharpe ? i : best, 0);

  const wrap = document.createElement("div");
  wrap.className = "panel";
  wrap.innerHTML = `
    <h2>${ticker.ticker}</h2>
    <div class="meta">${ticker.start} → ${ticker.end} • ${ticker.dates.length} bars • $10,000 starting capital • winner: <strong style="color:${COLORS[winnerIdx]}">${ticker.strategies[winnerIdx].name}</strong></div>
    <div class="chart-wrap"><canvas id="chart-${tIdx}"></canvas></div>
    <table>
      <thead><tr>
        <th>Strategy</th><th>Total Return</th><th>Sharpe</th><th>Max DD</th><th>Win Rate</th><th>Trades</th>
      </tr></thead>
      <tbody id="tbody-${tIdx}"></tbody>
    </table>`;
  container.appendChild(wrap);

  const tbody = document.getElementById(`tbody-${tIdx}`);
  ticker.strategies.forEach((s, i) => {
    const st = s.stats;
    const isWinner = i === winnerIdx;
    tbody.insertAdjacentHTML("beforeend",
      `<tr class="${isWinner ? 'winner' : ''}">
        <td><span style="color:${COLORS[i]}">●</span> ${s.name}${isWinner ? ' 🏆' : ''}</td>
        ${cell(st.total_return_pct, "%", true)}
        ${cell(st.sharpe, "", true)}
        ${cell(st.max_dd_pct, "%", true)}
        ${cell(st.win_rate_pct, "%")}
        ${cell(st.trades)}
      </tr>`);
  });

  const stride = Math.max(1, Math.floor(ticker.dates.length / 600));
  const labels = ticker.dates.filter((_, i) => i % stride === 0);
  const datasets = ticker.strategies.map((s, i) => ({
    label: s.name,
    data: s.equity.filter((_, j) => j % stride === 0),
    borderColor: COLORS[i],
    borderWidth: i === winnerIdx ? 2.5 : 1.2,
    pointRadius: 0,
    tension: 0,
  }));

  new Chart(document.getElementById(`chart-${tIdx}`), {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: "#e6edf3", boxWidth: 12 } },
        title: { display: true, text: "Equity Curves", color: "#e6edf3" },
      },
      scales: {
        x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
        y: { ticks: { color: "#7d8590", callback: v => "$" + v.toLocaleString() }, grid: { color: "#21262d" } },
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
