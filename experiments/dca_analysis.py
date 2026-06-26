"""DCA + RSI-dip buying — buy-and-hold variants with annual cash contributions.

Compares three approaches with the same total capital deployed:
  1. Lump Sum B&H — single $10k at start
  2. DCA Annual   — $10k start + $10k every year, invested immediately
  3. DCA RSI Dip  — $10k start + $10k every year, deployed only on RSI(14)<30,
                    end-of-year fallback if no dip occurred
  4. DCA RSI Dip 25 — same but RSI<25 (only the deeper dips)

Never sells. Metrics use money-weighted IRR since the capital base changes.

Usage: python dca_analysis.py RIO BHP
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from engine import _rsi

OUT = os.path.join(os.path.dirname(__file__), "dca_report.html")
START = "2010-01-01"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "daily")
INITIAL = 10_000.0
ANNUAL = 10_000.0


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


def _irr_money_weighted(cashflows, dates, final_value):
    """Approximate annualized IRR using Newton's method on NPV.

    cashflows: list of (date, amount) — negative = invested
    final_value: positive payout at last date
    """
    flows = list(cashflows) + [(dates[-1], final_value)]
    t0 = flows[0][0]
    years = [(d - t0).days / 365.25 for d, _ in flows]
    amounts = [a for _, a in flows]

    def npv(r):
        return sum(a / (1 + r) ** t for a, t in zip(amounts, years))

    # bisection
    lo, hi = -0.99, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return mid


def simulate_dca(price, mode="annual", rsi_threshold=30):
    """Simulate cash contributions + share accumulation.

    mode: "annual" = invest each contribution immediately
          "rsi"    = hold contribution as cash until RSI < threshold,
                     fallback to end-of-year invest
    """
    rsi = _rsi(price, 14) if mode == "rsi" else None

    shares = 0.0
    pending_cash = 0.0
    total_contributed = 0.0
    cashflows = []  # for IRR

    equity_series = []
    contrib_series = []
    deploy_dates = []  # when annual cash was actually invested

    last_contrib_year = price.index[0].year - 1

    for i in range(len(price)):
        date = price.index[i]
        p = float(price.iloc[i])

        # Initial contribution at first bar
        if i == 0:
            pending_cash += INITIAL
            total_contributed += INITIAL
            cashflows.append((date, -INITIAL))
            last_contrib_year = date.year

        # Annual contribution (skip year 0, already handled by initial)
        elif date.year > last_contrib_year:
            pending_cash += ANNUAL
            total_contributed += ANNUAL
            cashflows.append((date, -ANNUAL))
            last_contrib_year = date.year

        # Decide whether to deploy pending cash
        if pending_cash > 0:
            deploy = False
            if mode == "annual":
                deploy = True
            elif mode == "rsi":
                if not np.isnan(rsi.iloc[i]) and rsi.iloc[i] < rsi_threshold:
                    deploy = True
                # End-of-year fallback
                elif date.month == 12 and date.day >= 28:
                    deploy = True

            if deploy:
                shares += pending_cash / p
                pending_cash = 0.0
                deploy_dates.append(date)

        equity_series.append(shares * p + pending_cash)
        contrib_series.append(total_contributed)

    equity = pd.Series(equity_series, index=price.index)
    contrib = pd.Series(contrib_series, index=price.index)
    final_value = float(equity.iloc[-1])

    # Drawdown of value vs contributed (how often you were "underwater")
    underwater = (equity < contrib).sum()
    pct_underwater = underwater / len(equity) * 100

    irr = _irr_money_weighted(cashflows, list(price.index), final_value)

    return {
        "equity": equity,
        "contrib": contrib,
        "final_value": round(final_value, 2),
        "total_contributed": round(total_contributed, 2),
        "multiple": round(final_value / total_contributed, 2),
        "irr_pct": round(irr * 100, 2),
        "pct_time_underwater": round(pct_underwater, 1),
        "n_deploys": len(deploy_dates),
        "peak_value": round(float(equity.max()), 2),
        "max_dd_from_peak": round(float((equity / equity.cummax() - 1).min() * 100), 2),
    }


def lump_sum(price):
    shares = INITIAL / float(price.iloc[0])
    equity = shares * price
    contrib = pd.Series(INITIAL, index=price.index)
    final_value = float(equity.iloc[-1])
    cashflows = [(price.index[0], -INITIAL)]
    irr = _irr_money_weighted(cashflows, list(price.index), final_value)
    underwater = (equity < contrib).sum()
    return {
        "equity": equity,
        "contrib": contrib,
        "final_value": round(final_value, 2),
        "total_contributed": round(INITIAL, 2),
        "multiple": round(final_value / INITIAL, 2),
        "irr_pct": round(irr * 100, 2),
        "pct_time_underwater": round(underwater / len(equity) * 100, 1),
        "n_deploys": 1,
        "peak_value": round(float(equity.max()), 2),
        "max_dd_from_peak": round(float((equity / equity.cummax() - 1).min() * 100), 2),
    }


def run_ticker(ticker):
    print(f"Analyzing {ticker}...")
    price = get_price(ticker)
    print(f"  {len(price)} bars from {price.index[0].date()} to {price.index[-1].date()}")

    variants = {
        "Lump Sum B&H":     lump_sum(price),
        "DCA Annual":       simulate_dca(price, mode="annual"),
        "DCA RSI<30 Dip":   simulate_dca(price, mode="rsi", rsi_threshold=30),
        "DCA RSI<25 Dip":   simulate_dca(price, mode="rsi", rsi_threshold=25),
    }

    dates = [d.strftime("%Y-%m-%d") for d in price.index]
    return {
        "ticker": ticker,
        "start": dates[0],
        "end": dates[-1],
        "dates": dates,
        "variants": [
            {
                "name": name,
                "stats": {k: v for k, v in r.items() if k not in ("equity", "contrib")},
                "equity": [round(float(v), 2) for v in r["equity"].values],
                "contrib": [round(float(v), 2) for v in r["contrib"].values],
            }
            for name, r in variants.items()
        ],
    }


def main():
    tickers = sys.argv[1:] or ["RIO", "BHP"]
    payload = {"tickers": [run_ticker(t) for t in tickers]}

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    for t in payload["tickers"]:
        print(f"\n=== {t['ticker']} ===")
        print(f"{'Variant':<20}{'Contrib':>12}{'Final':>14}{'Multiple':>11}{'IRR':>9}{'Underwater':>13}")
        for v in t["variants"]:
            s = v["stats"]
            print(f"{v['name']:<20}${s['total_contributed']:>10,.0f}${s['final_value']:>12,.0f}{s['multiple']:>10.2f}x{s['irr_pct']:>7.2f}%{s['pct_time_underwater']:>11}%")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — DCA Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:0 0 4px; font-size:18px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .meta { color:var(--muted); font-size:12px; margin-bottom:16px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:24px; }
  .chart-wrap { position:relative; height:420px; margin-bottom:16px; }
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
  <h1>DCA Analysis — Buy & Hold with annual contributions + RSI dip-buying</h1>
  <div class="sub">$10,000 initial + $10,000 every year. Never sells. RSI variants only deploy fresh cash on dips.</div>
  <div id="container"></div>

<script>
const DATA = __DATA__;
const COLORS = ["#7d8590","#58a6ff","#ffd700","#3fb950"];

const cell = (v, suffix="", colorize=false) => {
  const cls = colorize ? (v >= 0 ? "pos" : "neg") : "";
  return `<td class="${cls}">${v}${suffix}</td>`;
};

const $ = n => "$" + Math.round(n).toLocaleString();

const container = document.getElementById("container");

DATA.tickers.forEach((ticker, tIdx) => {
  // Winner = highest multiple
  const winnerIdx = ticker.variants.reduce((best, v, i, arr) =>
    v.stats.multiple > arr[best].stats.multiple ? i : best, 0);

  const wrap = document.createElement("div");
  wrap.className = "panel";
  wrap.innerHTML = `
    <h2>${ticker.ticker}</h2>
    <div class="meta">${ticker.start} → ${ticker.end} • winner by money multiple: <strong style="color:${COLORS[winnerIdx]}">${ticker.variants[winnerIdx].name}</strong></div>
    <div class="chart-wrap"><canvas id="chart-${tIdx}"></canvas></div>
    <table>
      <thead><tr>
        <th>Variant</th><th>Contributed</th><th>Final Value</th><th>Multiple</th>
        <th>IRR</th><th>Peak</th><th>Max DD from Peak</th><th>% Time Underwater</th><th>Deploys</th>
      </tr></thead>
      <tbody id="tbody-${tIdx}"></tbody>
    </table>`;
  container.appendChild(wrap);

  const tbody = document.getElementById(`tbody-${tIdx}`);
  ticker.variants.forEach((v, i) => {
    const s = v.stats;
    const isWinner = i === winnerIdx;
    tbody.insertAdjacentHTML("beforeend",
      `<tr class="${isWinner ? 'winner' : ''}">
        <td><span style="color:${COLORS[i]}">●</span> ${v.name}${isWinner ? ' 🏆' : ''}</td>
        <td>${$(s.total_contributed)}</td>
        <td class="pos">${$(s.final_value)}</td>
        <td><strong>${s.multiple.toFixed(2)}x</strong></td>
        <td class="${s.irr_pct >= 0 ? 'pos' : 'neg'}">${s.irr_pct.toFixed(2)}%</td>
        <td>${$(s.peak_value)}</td>
        <td class="neg">${s.max_dd_from_peak.toFixed(1)}%</td>
        <td>${s.pct_time_underwater}%</td>
        <td>${s.n_deploys}</td>
      </tr>`);
  });

  const stride = Math.max(1, Math.floor(ticker.dates.length / 700));
  const labels = ticker.dates.filter((_, i) => i % stride === 0);

  const datasets = [];
  ticker.variants.forEach((v, i) => {
    datasets.push({
      label: v.name,
      data: v.equity.filter((_, j) => j % stride === 0),
      borderColor: COLORS[i],
      backgroundColor: COLORS[i] + "22",
      borderWidth: i === winnerIdx ? 2.5 : 1.5,
      pointRadius: 0,
      tension: 0,
    });
  });
  // Add total contributed line as a dashed baseline (use the DCA Annual contrib since they're all the same)
  const annualVariant = ticker.variants.find(v => v.name === "DCA Annual");
  datasets.push({
    label: "Total Contributed (cost basis)",
    data: annualVariant.contrib.filter((_, j) => j % stride === 0),
    borderColor: "#f85149",
    borderDash: [4, 4],
    borderWidth: 1.5,
    pointRadius: 0,
    tension: 0,
  });

  new Chart(document.getElementById(`chart-${tIdx}`), {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: "#e6edf3", boxWidth: 12 } },
        title: { display: true, text: "Portfolio value vs total contributed", color: "#e6edf3" },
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
