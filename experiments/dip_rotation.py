"""Rotating dip-buy strategy, 2024-01-01 → today.

Two variants:
  1. Rolling single-position ($100 compounded): one trade at a time,
     enter on RSI<30, exit at +10% TP or -10% SL, reinvest proceeds.
     Picks most-oversold ticker when multiple signal.

  2. Parallel flat-stake ($100 per signal): every RSI<30 signal gets
     its own $100, independently managed with same TP/SL rules.

Both produce equity curves over time.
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

OUT = os.path.join(os.path.dirname(__file__), "rotation_report.html")
START = "2023-12-01"  # extra month for RSI warmup
END_TODAY = pd.Timestamp.today().strftime("%Y-%m-%d")
SIM_START = pd.Timestamp("2024-01-01")
INVEST = 100.0
TP_PCT = 0.10
SL_PCT = -0.10
BATCH_SIZE = 50


def fetch_universe():
    UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    tickers = set()
    for name, url in [
        ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
        ("Nasdaq 100", "https://en.wikipedia.org/wiki/Nasdaq-100"),
        ("Russell 1000", "https://en.wikipedia.org/wiki/Russell_1000_Index"),
    ]:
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
    out = {}
    n = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        print(f"  batch {i // BATCH_SIZE + 1}/{n}", flush=True)
        try:
            df = yf.download(" ".join(chunk), start=START, end=END_TODAY, auto_adjust=True,
                             progress=False, group_by="ticker", threads=True)
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 100:
                        out[t] = sub["Close"]
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return out


def build_matrix(prices):
    """Stack all Close series into a DataFrame indexed by date, columns=tickers."""
    return pd.DataFrame(prices).sort_index()


def build_rsi_matrix(price_matrix):
    """Compute RSI(14) for every column in the price matrix."""
    return pd.DataFrame({t: _rsi(price_matrix[t].dropna(), 14) for t in price_matrix.columns})


def simulate_rolling(price_matrix, rsi_matrix):
    """Single-position compounding simulation."""
    dates = price_matrix.index
    dates = dates[dates >= SIM_START]

    capital = INVEST
    position = None  # { ticker, entry_price, entry_date, tp, sl }
    equity_curve = []
    trades = []

    for date in dates:
        if position is not None:
            price = price_matrix.loc[date, position["ticker"]]
            if pd.notna(price):
                pnl = (price / position["entry_price"] - 1)
                exit_reason = None
                if pnl >= TP_PCT:
                    exit_reason = "TP"
                elif pnl <= SL_PCT:
                    exit_reason = "SL"

                if exit_reason:
                    capital = position["shares"] * price
                    trades.append({
                        "ticker": position["ticker"],
                        "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
                        "exit_date": date.strftime("%Y-%m-%d"),
                        "entry_price": round(float(position["entry_price"]), 2),
                        "exit_price": round(float(price), 2),
                        "return_pct": round(float(pnl * 100), 2),
                        "days_held": (date - position["entry_date"]).days,
                        "exit_reason": exit_reason,
                        "capital_after": round(float(capital), 2),
                    })
                    position = None

        if position is None:
            rsis_today = rsi_matrix.loc[date] if date in rsi_matrix.index else None
            if rsis_today is not None:
                oversold = rsis_today[rsis_today < 30].dropna()
                oversold = oversold.sort_values()
                for ticker in oversold.index:
                    p = price_matrix.loc[date, ticker]
                    if pd.notna(p) and p > 0:
                        position = {
                            "ticker": ticker,
                            "entry_price": float(p),
                            "entry_date": date,
                            "shares": capital / float(p),
                        }
                        break

        mark_to_market = capital
        if position is not None:
            price = price_matrix.loc[date, position["ticker"]]
            if pd.notna(price):
                mark_to_market = position["shares"] * float(price)

        equity_curve.append({"date": date.strftime("%Y-%m-%d"), "equity": round(mark_to_market, 2)})

    final = equity_curve[-1]["equity"] if equity_curve else INVEST
    return {
        "equity_curve": equity_curve,
        "trades": trades,
        "final_value": round(final, 2),
        "total_return_pct": round((final / INVEST - 1) * 100, 2),
        "n_trades": len(trades),
        "n_tp": sum(1 for t in trades if t["exit_reason"] == "TP"),
        "n_sl": sum(1 for t in trades if t["exit_reason"] == "SL"),
        "win_rate": round(sum(1 for t in trades if t["return_pct"] > 0) / max(1, len(trades)) * 100, 1),
    }


def simulate_parallel(price_matrix, rsi_matrix):
    """Every signal gets its own $100. Independent bracket trades."""
    dates = price_matrix.index
    dates = dates[dates >= SIM_START]

    trades = []
    live_positions = {}  # (ticker, entry_date) → position dict

    for date in dates:
        # Check exits on live positions
        to_remove = []
        for key, position in live_positions.items():
            ticker = position["ticker"]
            price = price_matrix.loc[date, ticker]
            if pd.notna(price):
                pnl = (price / position["entry_price"] - 1)
                exit_reason = None
                if pnl >= TP_PCT:
                    exit_reason = "TP"
                elif pnl <= SL_PCT:
                    exit_reason = "SL"
                if exit_reason:
                    final_val = position["shares"] * float(price)
                    trades.append({
                        "ticker": ticker,
                        "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
                        "exit_date": date.strftime("%Y-%m-%d"),
                        "entry_price": round(float(position["entry_price"]), 2),
                        "exit_price": round(float(price), 2),
                        "return_pct": round(float(pnl * 100), 2),
                        "days_held": (date - position["entry_date"]).days,
                        "exit_reason": exit_reason,
                        "final_value": round(final_val, 2),
                    })
                    to_remove.append(key)
        for k in to_remove:
            del live_positions[k]

        # New entries — every RSI<30 signal that we don't already hold
        rsis_today = rsi_matrix.loc[date] if date in rsi_matrix.index else None
        if rsis_today is not None:
            oversold = rsis_today[rsis_today < 30].dropna()
            for ticker in oversold.index:
                already_in = any(p["ticker"] == ticker for p in live_positions.values())
                if already_in:
                    continue
                p = price_matrix.loc[date, ticker]
                if pd.notna(p) and p > 0:
                    key = (ticker, date)
                    live_positions[key] = {
                        "ticker": ticker,
                        "entry_price": float(p),
                        "entry_date": date,
                        "shares": INVEST / float(p),
                    }

    # Close any still-open positions at last available price
    for position in live_positions.values():
        ticker = position["ticker"]
        col = price_matrix[ticker].dropna()
        if len(col) == 0:
            continue
        last_price = float(col.iloc[-1])
        last_date = col.index[-1]
        pnl = (last_price / position["entry_price"] - 1)
        trades.append({
            "ticker": ticker,
            "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
            "exit_date": last_date.strftime("%Y-%m-%d"),
            "entry_price": round(float(position["entry_price"]), 2),
            "exit_price": round(last_price, 2),
            "return_pct": round(float(pnl * 100), 2),
            "days_held": (last_date - position["entry_date"]).days,
            "exit_reason": "OPEN",
            "final_value": round(position["shares"] * last_price, 2),
        })

    total_invested = len(trades) * INVEST
    total_final = sum(t["final_value"] for t in trades)
    return {
        "trades": trades,
        "n_trades": len(trades),
        "n_tp": sum(1 for t in trades if t["exit_reason"] == "TP"),
        "n_sl": sum(1 for t in trades if t["exit_reason"] == "SL"),
        "n_open": sum(1 for t in trades if t["exit_reason"] == "OPEN"),
        "total_invested": round(total_invested, 2),
        "total_final": round(total_final, 2),
        "overall_return_pct": round((total_final / max(1, total_invested) - 1) * 100, 2),
        "win_rate": round(sum(1 for t in trades if t["return_pct"] > 0) / max(1, len(trades)) * 100, 1),
    }


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers", flush=True)

    print("Building price/RSI matrices...", flush=True)
    pm = build_matrix(prices)
    rm = build_rsi_matrix(pm)

    print("Simulating rolling single-position...", flush=True)
    rolling = simulate_rolling(pm, rm)
    print(f"  {rolling['n_trades']} trades, final ${rolling['final_value']}, return {rolling['total_return_pct']}%")

    print("Simulating parallel all-signals...", flush=True)
    parallel = simulate_parallel(pm, rm)
    print(f"  {parallel['n_trades']} trades, ${parallel['total_invested']:,.0f} in, ${parallel['total_final']:,.0f} out, {parallel['overall_return_pct']}%")

    payload = {
        "sim_start": SIM_START.strftime("%Y-%m-%d"),
        "sim_end": END_TODAY,
        "invest_per_trade": INVEST,
        "tp_pct": TP_PCT * 100,
        "sl_pct": SL_PCT * 100,
        "rolling": rolling,
        "parallel": parallel,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Dip Rotation</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .stats-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:20px; }
  .stat { background:#1c2130; border-radius:8px; padding:14px; }
  .stat .label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  .stat .val { font-size:22px; font-weight:600; margin-top:4px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:7px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:380px; margin-bottom:16px; }
  @media (max-width: 900px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
  <h1>Dip Rotation — RSI&lt;30 entry, +10% TP / −10% SL</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">Rolling Single Position — $100 compounded</h2>
    <div class="stats-grid" id="rolling-stats"></div>
    <div class="chart-wrap"><canvas id="equity-chart"></canvas></div>
    <h3 style="margin-top:20px;font-size:14px">All trades (${DATA_ROLLING_COUNT} total)</h3>
    <div style="max-height:400px;overflow:auto">
      <table>
        <thead><tr><th>#</th><th>Ticker</th><th>Entry</th><th>Exit</th><th>Entry $</th><th>Exit $</th><th>Return</th><th>Days</th><th>Reason</th><th>Capital After</th></tr></thead>
        <tbody id="rolling-trades"></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Parallel All-Signals — $100 per signal</h2>
    <div class="stats-grid" id="parallel-stats"></div>
    <h3 style="margin-top:16px;font-size:14px">Top 20 best & worst trades</h3>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px">
      <table><thead><tr><th>Ticker</th><th>Entry</th><th>Return</th><th>Days</th><th>Exit</th></tr></thead>
      <tbody id="par-best"></tbody></table>
      <table><thead><tr><th>Ticker</th><th>Entry</th><th>Return</th><th>Days</th><th>Exit</th></tr></thead>
      <tbody id="par-worst"></tbody></table>
    </div>
  </div>

<script>
const DATA = __DATA__;
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;

document.getElementById("sub").textContent =
  `${DATA.sim_start} → ${DATA.sim_end} • $${DATA.invest_per_trade}/trade • +${DATA.tp_pct}% TP / ${DATA.sl_pct}% SL • RSI(14)<30 entry`;

// Rolling stats
const r = DATA.rolling;
[
  { l: "Final Value", v: "$" + r.final_value.toLocaleString(), g: r.final_value > 100 },
  { l: "Total Return", v: r.total_return_pct + "%", g: r.total_return_pct > 0 },
  { l: "Total Trades", v: r.n_trades },
  { l: "Win Rate", v: r.win_rate + "%", g: r.win_rate > 50 },
  { l: "Take Profit Exits", v: r.n_tp, g: true },
  { l: "Stop Loss Exits", v: r.n_sl, g: false },
  { l: "Starting Capital", v: "$100" },
  { l: "Multiple", v: (r.final_value / 100).toFixed(2) + "x", g: r.final_value > 100 },
].forEach(s => {
  const cls = s.g === true ? "pos" : s.g === false ? "neg" : "";
  document.getElementById("rolling-stats").insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.l}</div><div class="val ${cls}">${s.v}</div></div>`);
});

// Equity curve
const eq = r.equity_curve;
const stride = Math.max(1, Math.floor(eq.length / 500));
new Chart(document.getElementById("equity-chart"), {
  type: "line",
  data: {
    labels: eq.filter((_, i) => i % stride === 0).map(p => p.date),
    datasets: [{
      label: "Rolling Equity",
      data: eq.filter((_, i) => i % stride === 0).map(p => p.equity),
      borderColor: "#58a6ff",
      backgroundColor: "#58a6ff22",
      borderWidth: 2,
      pointRadius: 0,
      tension: 0,
      fill: true,
    }, {
      label: "Starting capital ($100)",
      data: eq.filter((_, i) => i % stride === 0).map(() => 100),
      borderColor: "#f85149",
      borderDash: [4, 4],
      borderWidth: 1.5,
      pointRadius: 0,
    }],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { labels: { color: "#e6edf3" } }, title: { display: true, text: "Capital over time", color: "#e6edf3" } },
    scales: {
      x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590", callback: v => "$" + v.toFixed(2) }, grid: { color: "#21262d" } },
    },
  },
});

// Rolling trades table
const rtb = document.getElementById("rolling-trades");
r.trades.forEach((t, i) => {
  rtb.insertAdjacentHTML("beforeend",
    `<tr>
      <td>${i + 1}</td>
      <td><strong>${t.ticker}</strong></td>
      <td>${t.entry_date}</td>
      <td>${t.exit_date}</td>
      <td>$${t.entry_price}</td>
      <td>$${t.exit_price}</td>
      ${cell(t.return_pct, "%", true)}
      <td>${t.days_held}</td>
      <td><span class="${t.exit_reason === 'TP' ? 'pos' : 'neg'}">${t.exit_reason}</span></td>
      <td>$${t.capital_after}</td>
    </tr>`);
});

// Parallel stats
const p = DATA.parallel;
[
  { l: "Total Trades", v: p.n_trades },
  { l: "Total Invested", v: "$" + p.total_invested.toLocaleString() },
  { l: "Total Final", v: "$" + Math.round(p.total_final).toLocaleString(), g: p.total_final > p.total_invested },
  { l: "Return", v: p.overall_return_pct + "%", g: p.overall_return_pct > 0 },
  { l: "Win Rate", v: p.win_rate + "%", g: p.win_rate > 50 },
  { l: "Take Profit", v: p.n_tp, g: true },
  { l: "Stop Loss", v: p.n_sl, g: false },
  { l: "Still Open", v: p.n_open },
].forEach(s => {
  const cls = s.g === true ? "pos" : s.g === false ? "neg" : "";
  document.getElementById("parallel-stats").insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.l}</div><div class="val ${cls}">${s.v}</div></div>`);
});

// Parallel best/worst
const sorted = [...p.trades].sort((a, b) => b.return_pct - a.return_pct);
const best = sorted.slice(0, 20);
const worst = sorted.slice(-20).reverse();
const fillP = (id, rows) => {
  const tb = document.getElementById(id);
  rows.forEach(t => {
    tb.insertAdjacentHTML("beforeend",
      `<tr><td><strong>${t.ticker}</strong></td><td>${t.entry_date}</td>${cell(t.return_pct, "%", true)}<td>${t.days_held}</td><td>${t.exit_reason}</td></tr>`);
  });
};
fillP("par-best", best);
fillP("par-worst", worst);
</script>
</body>
</html>
""".replace("${DATA_ROLLING_COUNT}", "<span id='rolling-count'></span>")


if __name__ == "__main__":
    main()
