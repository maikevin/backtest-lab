"""Synthetic options backtester — SPY weekly ATM calls on RSI<30 dips.

Uses VIX directly as IV proxy (VIX = 30-day implied vol on SPY).
Prices options via Black-Scholes on every bar.

Strategy:
  Entry: SPY RSI(14) < 30
  Instrument: ATM call with 7 calendar days to expiry
  Exit: +50% TP, or hold to expiry (intrinsic value at T=0)
  Size: 1 contract (100 shares), starting capital $1000
"""
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from bs import bs_price
from engine import _rsi

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "options_report.html")
START = "2020-01-01"
END = pd.Timestamp.today().strftime("%Y-%m-%d")
RSI_THRESHOLD = 30
DTE_DAYS = 7
TP_MULTIPLE = 1.50  # +50%
SL_MULTIPLE = 0.20  # -80% (limit loss to 80% of premium)
RISK_FREE_RATE = 0.045  # approx avg 2020-2026
STARTING_CASH = 1000.0
CONTRACTS_PER_TRADE = 1


def fetch_data():
    print("Fetching SPY + VIX...", flush=True)
    spy = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
    vix = yf.download("^VIX", start=START, end=END, auto_adjust=True, progress=False)
    for df in (spy, vix):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    return spy["Close"].dropna(), vix["Close"].dropna()


def simulate_options(spy, vix):
    rsi = _rsi(spy, 14)
    dates = spy.index

    cash = STARTING_CASH
    position = None
    equity_curve = []
    trades = []

    for i, date in enumerate(dates):
        spot = float(spy.iloc[i])
        iv = float(vix.reindex([date]).iloc[0] / 100) if date in vix.index else 0.20
        if pd.isna(iv):
            iv = 0.20

        # Mark existing position
        if position is not None:
            days_left = (position["expiry_date"] - date).days
            T = max(0, days_left) / 365.0
            current_val = bs_price(spot, position["strike"], T, RISK_FREE_RATE, iv, "call")
            current_val *= 100 * position["contracts"]

            entry_cost = position["entry_cost"]
            multiple = current_val / entry_cost if entry_cost > 0 else 0

            exit_reason = None
            if multiple >= TP_MULTIPLE:
                exit_reason = "TP"
            elif multiple <= SL_MULTIPLE:
                exit_reason = "SL"
            elif days_left <= 0:
                exit_reason = "EXPIRY"
                # At expiry use intrinsic
                intrinsic = max(0, spot - position["strike"]) * 100 * position["contracts"]
                current_val = intrinsic

            if exit_reason:
                cash += current_val
                trades.append({
                    "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
                    "exit_date": date.strftime("%Y-%m-%d"),
                    "days_held": (date - position["entry_date"]).days,
                    "strike": round(position["strike"], 2),
                    "entry_spot": round(position["entry_spot"], 2),
                    "exit_spot": round(spot, 2),
                    "entry_iv_pct": round(position["entry_iv"] * 100, 2),
                    "exit_iv_pct": round(iv * 100, 2),
                    "entry_cost": round(entry_cost, 2),
                    "exit_value": round(current_val, 2),
                    "pnl": round(current_val - entry_cost, 2),
                    "pnl_pct": round((current_val / entry_cost - 1) * 100, 2) if entry_cost > 0 else 0,
                    "exit_reason": exit_reason,
                    "cash_after": round(cash, 2),
                })
                position = None

        # Entry signal
        if position is None and not pd.isna(rsi.iloc[i]) and rsi.iloc[i] < RSI_THRESHOLD:
            strike = round(spot)  # ATM
            T = DTE_DAYS / 365.0
            premium = bs_price(spot, strike, T, RISK_FREE_RATE, iv, "call")
            cost = premium * 100 * CONTRACTS_PER_TRADE
            if cost <= cash and cost > 0:
                expiry_date = date + pd.Timedelta(days=DTE_DAYS)
                position = {
                    "entry_date": date,
                    "expiry_date": expiry_date,
                    "strike": strike,
                    "entry_spot": spot,
                    "entry_iv": iv,
                    "entry_cost": cost,
                    "contracts": CONTRACTS_PER_TRADE,
                }
                cash -= cost

        # Mark to market for equity curve
        mtm = cash
        if position is not None:
            days_left = (position["expiry_date"] - date).days
            T = max(0, days_left) / 365.0
            current_val = bs_price(spot, position["strike"], T, RISK_FREE_RATE, iv, "call")
            mtm += current_val * 100 * position["contracts"]

        equity_curve.append({
            "date": date.strftime("%Y-%m-%d"),
            "equity": round(mtm, 2),
            "spy": round(spot, 2),
        })

    # Close any open position at last mark
    if position is not None and equity_curve:
        cash = equity_curve[-1]["equity"]

    return equity_curve, trades


def main():
    spy, vix = fetch_data()
    print(f"SPY: {spy.index[0].date()} → {spy.index[-1].date()} ({len(spy)} bars)")
    print(f"VIX: {vix.index[0].date()} → {vix.index[-1].date()}")

    print("Simulating options strategy...", flush=True)
    equity, trades = simulate_options(spy, vix)

    final = equity[-1]["equity"]
    total_return = (final / STARTING_CASH - 1) * 100

    # SPY benchmark
    spy_start = float(spy.iloc[0])
    spy_final = float(spy.iloc[-1])
    spy_return = (spy_final / spy_start - 1) * 100
    spy_equity = [{"date": d.strftime("%Y-%m-%d"),
                   "equity": round(STARTING_CASH * float(spy.loc[d]) / spy_start, 2)}
                  for d in spy.index]

    # Stats
    tp_count = sum(1 for t in trades if t["exit_reason"] == "TP")
    sl_count = sum(1 for t in trades if t["exit_reason"] == "SL")
    exp_count = sum(1 for t in trades if t["exit_reason"] == "EXPIRY")
    wins = sum(1 for t in trades if t["pnl"] > 0)
    losses = sum(1 for t in trades if t["pnl"] <= 0)
    win_pnls = [t["pnl"] for t in trades if t["pnl"] > 0]
    loss_pnls = [t["pnl"] for t in trades if t["pnl"] <= 0]

    stats = {
        "start_capital": STARTING_CASH,
        "final_equity": round(final, 2),
        "total_return_pct": round(total_return, 2),
        "spy_return_pct": round(spy_return, 2),
        "vs_spy": round(total_return - spy_return, 2),
        "n_trades": len(trades),
        "n_tp": tp_count,
        "n_sl": sl_count,
        "n_expiry": exp_count,
        "win_rate": round(wins / max(1, len(trades)) * 100, 1),
        "avg_win": round(float(np.mean(win_pnls)), 2) if win_pnls else 0,
        "avg_loss": round(float(np.mean(loss_pnls)), 2) if loss_pnls else 0,
        "biggest_win": max((t["pnl"] for t in trades), default=0),
        "biggest_loss": min((t["pnl"] for t in trades), default=0),
    }

    payload = {
        "start": START,
        "end": END,
        "rsi_threshold": RSI_THRESHOLD,
        "dte": DTE_DAYS,
        "tp_multiple": TP_MULTIPLE,
        "sl_multiple": SL_MULTIPLE,
        "stats": stats,
        "equity_curve": equity,
        "spy_curve": spy_equity,
        "trades": trades,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\n=== Results ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — SPY Weekly Options</title>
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
  th, td { text-align:right; padding:8px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:420px; }
  .caveat { background:#3a2a14; border-left:3px solid #f0883e; padding:12px 16px; border-radius:6px; margin-bottom:24px; font-size:13px; color:#f0c89e; }
</style>
</head>
<body>
  <h1>SPY Weekly ATM Calls — RSI&lt;30 Dip Buying</h1>
  <div class="sub" id="sub"></div>

  <div class="caveat">
    <strong>Synthetic pricing caveat:</strong> Options are priced via Black-Scholes using VIX as IV.
    Real option markets have bid-ask spreads, IV skew, and pin risk — actual fills would be worse by 10-20%.
    These results represent the <em>directional edge</em> of the strategy, not a live-tradeable P&L.
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Results</h2>
    <div class="stats-grid" id="stats"></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Equity curve vs SPY buy & hold</h2>
    <div class="chart-wrap"><canvas id="chart"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">All trades</h2>
    <div style="max-height:500px;overflow:auto">
      <table>
        <thead><tr>
          <th>#</th><th>Entry</th><th>Exit</th><th>Days</th><th>Strike</th>
          <th>Entry Spot</th><th>Exit Spot</th><th>IV%</th>
          <th>Cost</th><th>Exit $</th><th>P&L</th><th>P&L %</th><th>Reason</th><th>Cash After</th>
        </tr></thead>
        <tbody id="trades"></tbody>
      </table>
    </div>
  </div>

<script>
const DATA = __DATA__;
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;

document.getElementById("sub").textContent =
  `${DATA.start} → ${DATA.end} • $${DATA.stats.start_capital} starting • RSI<${DATA.rsi_threshold} entry • ${DATA.dte}-day ATM calls • +${((DATA.tp_multiple-1)*100).toFixed(0)}% TP / hold-to-expiry`;

const s = DATA.stats;
[
  { l: "Starting Capital", v: "$" + s.start_capital },
  { l: "Final Equity", v: "$" + s.final_equity.toLocaleString(), g: s.final_equity >= s.start_capital },
  { l: "Total Return", v: s.total_return_pct + "%", g: s.total_return_pct >= 0 },
  { l: "vs SPY B&H", v: (s.vs_spy >= 0 ? "+" : "") + s.vs_spy + "%", g: s.vs_spy >= 0 },
  { l: "Trades", v: s.n_trades },
  { l: "Win Rate", v: s.win_rate + "%", g: s.win_rate >= 50 },
  { l: "Take Profit", v: s.n_tp, g: true },
  { l: "Expired", v: s.n_expiry },
  { l: "Stopped Out", v: s.n_sl, g: false },
  { l: "Avg Win", v: "$" + s.avg_win, g: true },
  { l: "Avg Loss", v: "$" + s.avg_loss, g: false },
  { l: "Biggest Win", v: "$" + s.biggest_win, g: true },
].forEach(st => {
  const cls = st.g === true ? "pos" : st.g === false ? "neg" : "";
  document.getElementById("stats").insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${st.l}</div><div class="val ${cls}">${st.v}</div></div>`);
});

// Chart
const stride = Math.max(1, Math.floor(DATA.equity_curve.length / 600));
const labels = DATA.equity_curve.filter((_, i) => i % stride === 0).map(p => p.date);
const equityData = DATA.equity_curve.filter((_, i) => i % stride === 0).map(p => p.equity);
const spyData = DATA.spy_curve.filter((_, i) => i % stride === 0).map(p => p.equity);

new Chart(document.getElementById("chart"), {
  type: "line",
  data: {
    labels,
    datasets: [
      { label: "Options Strategy", data: equityData, borderColor: "#58a6ff", backgroundColor: "#58a6ff22", borderWidth: 2, pointRadius: 0, tension: 0, fill: true },
      { label: "SPY Buy & Hold", data: spyData, borderColor: "#f0883e", borderDash: [5, 5], borderWidth: 2, pointRadius: 0, tension: 0 },
    ],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { labels: { color: "#e6edf3" } } },
    scales: {
      x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590", callback: v => "$" + v.toLocaleString() }, grid: { color: "#21262d" } },
    },
  },
});

// Trades table
const tb = document.getElementById("trades");
DATA.trades.forEach((t, i) => {
  tb.insertAdjacentHTML("beforeend",
    `<tr>
      <td>${i + 1}</td><td>${t.entry_date}</td><td>${t.exit_date}</td><td>${t.days_held}</td>
      <td>$${t.strike}</td><td>$${t.entry_spot}</td><td>$${t.exit_spot}</td>
      <td>${t.entry_iv_pct}%</td>
      <td>$${t.entry_cost}</td><td>$${t.exit_value}</td>
      ${cell(t.pnl, "", true)} ${cell(t.pnl_pct, "%", true)}
      <td>${t.exit_reason}</td><td>$${t.cash_after}</td>
    </tr>`);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
