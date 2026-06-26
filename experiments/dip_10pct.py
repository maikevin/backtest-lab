"""How many stocks gave you a +10% win after buying the 2024 dip?

Two entry strategies tested:
  A) Perfect hindsight — entry at each stock's individual trough during the window
  B) RSI trigger — entry on the first day RSI(14) < 30 during the window

For each: $100 per stock, +10% take profit, 60 trading day max hold.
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

OUT = os.path.join(os.path.dirname(__file__), "dip10_report.html")
START = "2024-06-01"
END = "2024-12-31"
WINDOW_START = pd.Timestamp("2024-07-16")
WINDOW_END = pd.Timestamp("2024-09-20")
INVEST = 100.0
TAKE_PROFIT = 0.10  # +10%
MAX_HOLD_BARS = 60  # trading days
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
    out = {}
    n = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        print(f"  batch {i // BATCH_SIZE + 1}/{n}", flush=True)
        try:
            df = yf.download(" ".join(chunk), start=START, end=END, auto_adjust=True,
                             progress=False, group_by="ticker", threads=True)
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 50:
                        out[t] = sub["Close"]
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return out


def simulate_take_profit(price, entry_idx):
    """Enter at entry_idx, exit at +10% or end of data or MAX_HOLD_BARS."""
    entry_price = float(price.iloc[entry_idx])
    target = entry_price * (1 + TAKE_PROFIT)
    end_idx = min(len(price), entry_idx + MAX_HOLD_BARS + 1)

    for j in range(entry_idx + 1, end_idx):
        p = float(price.iloc[j])
        if p >= target:
            days_held = (price.index[j] - price.index[entry_idx]).days
            return {
                "hit_10pct": True,
                "entry_price": round(entry_price, 2),
                "exit_price": round(p, 2),
                "exit_date": price.index[j].strftime("%Y-%m-%d"),
                "days_held": days_held,
                "return_pct": round((p / entry_price - 1) * 100, 2),
                "final_value": round(INVEST * (p / entry_price), 2),
            }

    # Didn't hit target — exit at end of holding period
    exit_p = float(price.iloc[end_idx - 1])
    days_held = (price.index[end_idx - 1] - price.index[entry_idx]).days
    return {
        "hit_10pct": False,
        "entry_price": round(entry_price, 2),
        "exit_price": round(exit_p, 2),
        "exit_date": price.index[end_idx - 1].strftime("%Y-%m-%d"),
        "days_held": days_held,
        "return_pct": round((exit_p / entry_price - 1) * 100, 2),
        "final_value": round(INVEST * (exit_p / entry_price), 2),
    }


def strategy_perfect_trough(ticker, price):
    """Entry at the individual stock's lowest price during the window."""
    mask = (price.index >= WINDOW_START) & (price.index <= WINDOW_END)
    window = price[mask]
    if len(window) < 5:
        return None
    trough_date = window.idxmin()
    entry_idx = price.index.get_loc(trough_date)
    res = simulate_take_profit(price, entry_idx)
    res.update({"ticker": ticker, "entry_date": trough_date.strftime("%Y-%m-%d"),
                "strategy": "Perfect Trough"})
    return res


def strategy_rsi_trigger(ticker, price):
    """Entry on first day RSI(14) < 30 during the window."""
    rsi = _rsi(price, 14)
    mask = (price.index >= WINDOW_START) & (price.index <= WINDOW_END) & (rsi < 30)
    triggers = price.index[mask]
    if len(triggers) == 0:
        return None
    entry_date = triggers[0]
    entry_idx = price.index.get_loc(entry_date)
    res = simulate_take_profit(price, entry_idx)
    res.update({"ticker": ticker, "entry_date": entry_date.strftime("%Y-%m-%d"),
                "strategy": "RSI<30 Trigger"})
    return res


def aggregate(rows, strategy_name):
    if not rows:
        return None
    hits = [r for r in rows if r["hit_10pct"]]
    misses = [r for r in rows if not r["hit_10pct"]]

    total_invested = len(rows) * INVEST
    total_final = sum(r["final_value"] for r in rows)
    overall_return = (total_final / total_invested - 1) * 100

    return {
        "strategy": strategy_name,
        "n_trades": len(rows),
        "n_hits": len(hits),
        "n_misses": len(misses),
        "hit_rate_pct": round(len(hits) / len(rows) * 100, 1),
        "total_invested": round(total_invested, 2),
        "total_final": round(total_final, 2),
        "overall_return_pct": round(overall_return, 2),
        "mean_return_pct": round(float(np.mean([r["return_pct"] for r in rows])), 2),
        "mean_hit_days": round(float(np.mean([r["days_held"] for r in hits])), 1) if hits else 0,
        "best_trade": max(rows, key=lambda r: r["return_pct"]),
        "worst_trade": min(rows, key=lambda r: r["return_pct"]),
    }


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers", flush=True)

    print("Running Perfect Trough strategy...", flush=True)
    perfect_rows = []
    for ticker, price in prices.items():
        try:
            r = strategy_perfect_trough(ticker, price)
            if r is not None:
                perfect_rows.append(r)
        except Exception:
            continue

    print("Running RSI Trigger strategy...", flush=True)
    rsi_rows = []
    for ticker, price in prices.items():
        try:
            r = strategy_rsi_trigger(ticker, price)
            if r is not None:
                rsi_rows.append(r)
        except Exception:
            continue

    perfect_agg = aggregate(perfect_rows, "Perfect Trough")
    rsi_agg = aggregate(rsi_rows, "RSI<30 Trigger")

    payload = {
        "window_start": WINDOW_START.strftime("%Y-%m-%d"),
        "window_end": WINDOW_END.strftime("%Y-%m-%d"),
        "invest_per_trade": INVEST,
        "take_profit_pct": TAKE_PROFIT * 100,
        "max_hold_bars": MAX_HOLD_BARS,
        "perfect": perfect_agg,
        "rsi": rsi_agg,
        "perfect_trades": sorted(perfect_rows, key=lambda r: r["return_pct"], reverse=True),
        "rsi_trades": sorted(rsi_rows, key=lambda r: r["return_pct"], reverse=True),
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    for agg in (perfect_agg, rsi_agg):
        if agg is None:
            continue
        print(f"\n=== {agg['strategy']} ===")
        print(f"  Trades:         {agg['n_trades']}")
        print(f"  Hit +10%:       {agg['n_hits']} ({agg['hit_rate_pct']}%)")
        print(f"  Total invested: ${agg['total_invested']:,.0f}")
        print(f"  Total final:    ${agg['total_final']:,.0f}")
        print(f"  Return:         {agg['overall_return_pct']}%")
        print(f"  Mean hit days:  {agg['mean_hit_days']}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Dip +10% Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  h3 { margin:0 0 8px; font-size:14px; }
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
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
  .winner { background:#1a2f1a; }
  @media (max-width: 1000px) { .grid-2 { grid-template-columns: 1fr; } .stats-grid { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
  <h1>Dip Buying — "Did I get +10%?"</h1>
  <div class="sub" id="sub"></div>

  <div id="strategies"></div>

<script>
const DATA = __DATA__;
const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;

document.getElementById("sub").textContent =
  `Window: ${DATA.window_start} → ${DATA.window_end} • $${DATA.invest_per_trade}/trade • +${DATA.take_profit_pct}% take profit • ${DATA.max_hold_bars}-bar max hold`;

const container = document.getElementById("strategies");

[DATA.perfect, DATA.rsi].forEach((s, sIdx) => {
  if (!s) return;
  const trades = sIdx === 0 ? DATA.perfect_trades : DATA.rsi_trades;

  const panel = document.createElement("div");
  panel.className = "panel";
  panel.innerHTML = `
    <h2 style="margin-top:0">${s.strategy}</h2>
    <div class="stats-grid" style="margin-bottom:20px">
      <div class="stat"><div class="label">Trades</div><div class="val">${s.n_trades}</div></div>
      <div class="stat"><div class="label">Hit +10%</div><div class="val pos">${s.n_hits}</div></div>
      <div class="stat"><div class="label">Hit Rate</div><div class="val ${s.hit_rate_pct >= 50 ? 'pos' : 'neg'}">${s.hit_rate_pct}%</div></div>
      <div class="stat"><div class="label">Mean Days to Hit</div><div class="val">${s.mean_hit_days}</div></div>
      <div class="stat"><div class="label">Total Invested</div><div class="val">$${s.total_invested.toLocaleString()}</div></div>
      <div class="stat"><div class="label">Total Final</div><div class="val pos">$${Math.round(s.total_final).toLocaleString()}</div></div>
      <div class="stat"><div class="label">Overall Return</div><div class="val ${s.overall_return_pct >= 0 ? 'pos' : 'neg'}">${s.overall_return_pct}%</div></div>
      <div class="stat"><div class="label">Mean Return/Trade</div><div class="val ${s.mean_return_pct >= 0 ? 'pos' : 'neg'}">${s.mean_return_pct}%</div></div>
    </div>
    <div class="grid-2">
      <div><h3>🏆 Best 10 trades</h3>
        <table><thead><tr><th>Ticker</th><th>Entry</th><th>Exit</th><th>Return</th><th>Days</th></tr></thead>
        <tbody id="best-${sIdx}"></tbody></table></div>
      <div><h3>💀 Worst 10 trades</h3>
        <table><thead><tr><th>Ticker</th><th>Entry</th><th>Exit</th><th>Return</th><th>Days</th></tr></thead>
        <tbody id="worst-${sIdx}"></tbody></table></div>
    </div>
  `;
  container.appendChild(panel);

  const bestRows = trades.slice(0, 10);
  const worstRows = trades.slice(-10).reverse();

  const fill = (id, rows) => {
    const tb = document.getElementById(id);
    rows.forEach(r => {
      tb.insertAdjacentHTML("beforeend",
        `<tr class="${r.hit_10pct ? 'winner' : ''}">
          <td><strong>${r.ticker}</strong></td>
          <td>$${r.entry_price}</td>
          <td>$${r.exit_price}</td>
          ${cell(r.return_pct, "%", true)}
          <td>${r.days_held}</td>
        </tr>`);
    });
  };
  fill(`best-${sIdx}`, bestRows);
  fill(`worst-${sIdx}`, worstRows);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
