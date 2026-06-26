"""Historical backtest of the Minervini trend template.

At each monthly rebalance from 2015-01 → today, scan the universe for stocks
passing the 9-point trend template, pick the top N by RS rank, equal-weight
a basket, hold for HOLD_MONTHS, measure forward return vs SPY.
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

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "trend_template_backtest_report.html")
START = "2013-01-01"  # need ~2 years warmup for SMA200 + RS calc
END = pd.Timestamp.today().strftime("%Y-%m-%d")
SIM_START = pd.Timestamp("2015-01-01")
HOLD_MONTHS = 3       # hold each basket 3 months
TOP_N = 20            # top 20 by RS rank from passing names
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
            df = yf.download(" ".join(chunk), start=START, end=END, auto_adjust=True,
                             progress=False, group_by="ticker", threads=True)
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    close = sub["Close"].dropna() if "Close" in sub.columns else None
                    if close is not None and len(close) >= 300:
                        out[t] = close
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return out


def passes_template_at(close, sma50, sma150, sma200, spy_close, date):
    """Check Minervini template for ONE ticker at a specific historical date."""
    if date not in close.index:
        return False, 0

    idx = close.index.get_loc(date)
    if idx < 252:
        return False, 0

    current = float(close.iloc[idx])
    s50 = float(sma50.iloc[idx])
    s150 = float(sma150.iloc[idx])
    s200 = float(sma200.iloc[idx])

    if any(pd.isna([current, s50, s150, s200])):
        return False, 0

    # 52-week range
    window_start = max(0, idx - 252)
    window = close.iloc[window_start:idx + 1]
    high_52w = float(window.max())
    low_52w = float(window.min())
    if high_52w <= 0 or low_52w <= 0:
        return False, 0

    pct_off_high = (current / high_52w - 1) * 100
    pct_above_low = (current / low_52w - 1) * 100

    # SMA200 rising over last month
    sma200_month_ago = float(sma200.iloc[max(0, idx - 22)])
    sma200_rising = s200 > sma200_month_ago

    checks = [
        current > s150,
        current > s200,
        s150 > s200,
        sma200_rising,
        s50 > s150 and s50 > s200,
        current > s50,
        pct_off_high >= -25,
        pct_above_low >= 30,
    ]
    passed = sum(1 for c in checks if c)
    return passed >= 7, passed


def rs_at(close, spy_close, date, lookback=252):
    """Relative strength vs SPY at a date."""
    if date not in close.index or date not in spy_close.index:
        return None
    cidx = close.index.get_loc(date)
    sidx = spy_close.index.get_loc(date)
    if cidx < lookback or sidx < lookback:
        return None
    stock_ret = float(close.iloc[cidx] / close.iloc[cidx - lookback] - 1)
    spy_ret = float(spy_close.iloc[sidx] / spy_close.iloc[sidx - lookback] - 1)
    return stock_ret - spy_ret


def forward_return(close, entry_date, hold_months):
    """Return over hold_months after entry_date."""
    if entry_date not in close.index:
        return None
    idx = close.index.get_loc(entry_date)
    target_date = entry_date + pd.Timedelta(days=hold_months * 30)
    # Find nearest trading day >= target
    future = close.index[close.index > target_date]
    if len(future) == 0:
        exit_idx = len(close) - 1
    else:
        exit_idx = close.index.get_loc(future[0])
    if exit_idx <= idx:
        return None
    return (float(close.iloc[exit_idx]) / float(close.iloc[idx]) - 1) * 100


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers", flush=True)

    print("Fetching SPY benchmark...", flush=True)
    spy = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"].dropna()

    print("Pre-computing SMAs for every ticker...", flush=True)
    sma_data = {}
    for ticker, close in prices.items():
        sma_data[ticker] = {
            "close": close,
            "sma50": close.rolling(50).mean(),
            "sma150": close.rolling(150).mean(),
            "sma200": close.rolling(200).mean(),
        }

    # Monthly rebalance dates
    rebalance_dates = pd.date_range(SIM_START, pd.Timestamp(END), freq="MS")
    print(f"Rebalance dates: {len(rebalance_dates)}", flush=True)

    all_trades = []
    monthly_results = []

    for i, target_date in enumerate(rebalance_dates):
        # Find nearest trading day <= target_date in SPY
        valid = spy_close.index[spy_close.index <= target_date]
        if len(valid) == 0:
            continue
        date = valid[-1]
        if i % 12 == 0:
            print(f"  {date.strftime('%Y-%m')}  ({i+1}/{len(rebalance_dates)})", flush=True)

        # Scan universe at this historical point
        candidates = []
        for ticker, d in sma_data.items():
            passed, score = passes_template_at(d["close"], d["sma50"], d["sma150"], d["sma200"], spy_close, date)
            if not passed:
                continue
            rs = rs_at(d["close"], spy_close, date)
            if rs is None:
                continue
            candidates.append((ticker, rs, score))

        if not candidates:
            monthly_results.append({
                "date": date.strftime("%Y-%m-%d"),
                "n_candidates": 0,
                "mean_return": None,
                "spy_return": forward_return(spy_close, date, HOLD_MONTHS),
            })
            continue

        # Take top N by RS
        candidates.sort(key=lambda x: x[1], reverse=True)
        selection = candidates[:TOP_N]

        # Forward returns
        returns = []
        for ticker, rs, score in selection:
            close = sma_data[ticker]["close"]
            ret = forward_return(close, date, HOLD_MONTHS)
            if ret is None:
                continue
            returns.append(ret)
            all_trades.append({
                "rebalance_date": date.strftime("%Y-%m-%d"),
                "ticker": ticker,
                "rs": round(rs * 100, 2),
                "forward_return_pct": round(ret, 2),
            })

        spy_ret = forward_return(spy_close, date, HOLD_MONTHS)

        monthly_results.append({
            "date": date.strftime("%Y-%m-%d"),
            "n_candidates": len(candidates),
            "n_picked": len(selection),
            "mean_return": round(float(np.mean(returns)), 2) if returns else None,
            "median_return": round(float(np.median(returns)), 2) if returns else None,
            "spy_return": round(spy_ret, 2) if spy_ret is not None else None,
            "edge": round(float(np.mean(returns)) - spy_ret, 2) if (returns and spy_ret is not None) else None,
            "win_rate": round(sum(1 for r in returns if r > 0) / len(returns) * 100, 1) if returns else 0,
        })

    # Overall stats
    valid_months = [m for m in monthly_results if m["mean_return"] is not None]
    all_returns = [t["forward_return_pct"] for t in all_trades]
    all_edges = [m["edge"] for m in valid_months if m["edge"] is not None]

    summary = {
        "n_rebalances": len(valid_months),
        "n_total_trades": len(all_trades),
        "mean_trade_return": round(float(np.mean(all_returns)), 2) if all_returns else 0,
        "median_trade_return": round(float(np.median(all_returns)), 2) if all_returns else 0,
        "win_rate": round(sum(1 for r in all_returns if r > 0) / len(all_returns) * 100, 1) if all_returns else 0,
        "pct_months_beat_spy": round(sum(1 for e in all_edges if e > 0) / len(all_edges) * 100, 1) if all_edges else 0,
        "mean_edge_per_month": round(float(np.mean(all_edges)), 2) if all_edges else 0,
        "biggest_winner": max(all_trades, key=lambda t: t["forward_return_pct"]) if all_trades else None,
        "biggest_loser": min(all_trades, key=lambda t: t["forward_return_pct"]) if all_trades else None,
    }

    # Equity curve — compounding basket returns
    equity = 100.0
    spy_equity = 100.0
    equity_curve = []
    for m in monthly_results:
        if m["mean_return"] is not None:
            equity *= (1 + m["mean_return"] / 100 / (12 / HOLD_MONTHS))  # approximate scaling
            spy_equity *= (1 + m["spy_return"] / 100 / (12 / HOLD_MONTHS)) if m["spy_return"] else 1.0
        equity_curve.append({
            "date": m["date"],
            "strategy": round(equity, 2),
            "spy": round(spy_equity, 2),
        })

    payload = {
        "sim_start": SIM_START.strftime("%Y-%m-%d"),
        "sim_end": END,
        "hold_months": HOLD_MONTHS,
        "top_n": TOP_N,
        "summary": summary,
        "monthly": monthly_results,
        "equity_curve": equity_curve,
        "top_winners": sorted(all_trades, key=lambda t: t["forward_return_pct"], reverse=True)[:25],
        "top_losers": sorted(all_trades, key=lambda t: t["forward_return_pct"])[:25],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Trend Template Backtest</title>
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
  th, td { text-align:right; padding:7px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:400px; }
  .grid-2 { display:grid; grid-template-columns: 1fr 1fr; gap:20px; }
</style>
</head>
<body>
  <h1>Minervini Trend Template — Historical Backtest</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <div class="stats-grid" id="stats"></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Equity curve vs SPY</h2>
    <div class="chart-wrap"><canvas id="chart"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Month-by-month results</h2>
    <div style="max-height:400px;overflow:auto">
      <table><thead><tr><th>Date</th><th>Candidates</th><th>Picked</th><th>Basket Return</th><th>SPY Return</th><th>Edge</th><th>Win Rate</th></tr></thead><tbody id="monthly"></tbody></table>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">🏆 Top 25 Winners</h2>
      <table><thead><tr><th>Date</th><th>Ticker</th><th>Return</th></tr></thead><tbody id="winners"></tbody></table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">💀 Top 25 Losers</h2>
      <table><thead><tr><th>Date</th><th>Ticker</th><th>Return</th></tr></thead><tbody id="losers"></tbody></table>
    </div>
  </div>

<script>
const DATA = __DATA__;
const S = DATA.summary;

document.getElementById("sub").textContent =
  `${DATA.sim_start} → ${DATA.sim_end} • Monthly rebalance • Top ${DATA.top_n} by RS rank • Hold ${DATA.hold_months} months`;

[
  { l: "Total Trades", v: S.n_total_trades },
  { l: "Mean Trade Return", v: S.mean_trade_return + "%", g: S.mean_trade_return > 0 },
  { l: "Median Trade Return", v: S.median_trade_return + "%", g: S.median_trade_return > 0 },
  { l: "Trade Win Rate", v: S.win_rate + "%", g: S.win_rate > 50 },
  { l: "Rebalances", v: S.n_rebalances },
  { l: "% Months Beat SPY", v: S.pct_months_beat_spy + "%", g: S.pct_months_beat_spy > 50 },
  { l: "Mean Edge/Month", v: S.mean_edge_per_month + "%", g: S.mean_edge_per_month > 0 },
  { l: "Biggest Winner", v: S.biggest_winner ? S.biggest_winner.ticker + " +" + S.biggest_winner.forward_return_pct + "%" : "—", g: true },
].forEach(s => {
  const cls = s.g === true ? "pos" : s.g === false ? "neg" : "";
  document.getElementById("stats").insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${s.l}</div><div class="val ${cls}">${s.v}</div></div>`);
});

const eq = DATA.equity_curve;
new Chart(document.getElementById("chart"), {
  type: "line",
  data: {
    labels: eq.map(p => p.date),
    datasets: [
      { label: "Trend Template Basket", data: eq.map(p => p.strategy), borderColor: "#58a6ff", backgroundColor: "#58a6ff22", borderWidth: 2, pointRadius: 0, fill: true, tension: 0 },
      { label: "SPY Buy & Hold", data: eq.map(p => p.spy), borderColor: "#f0883e", borderDash: [5, 5], borderWidth: 2, pointRadius: 0, tension: 0 },
    ],
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { labels: { color: "#e6edf3" } } },
    scales: {
      x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590", callback: v => "$" + v.toFixed(0) }, grid: { color: "#21262d" } },
    },
  },
});

const cell = (v, s="", c=false) => `<td class="${c ? (v >= 0 ? 'pos' : 'neg') : ''}">${v}${s}</td>`;

const mb = document.getElementById("monthly");
DATA.monthly.forEach(m => {
  mb.insertAdjacentHTML("beforeend",
    `<tr>
      <td>${m.date}</td>
      <td>${m.n_candidates}</td>
      <td>${m.n_picked ?? "—"}</td>
      ${m.mean_return != null ? cell(m.mean_return, "%", true) : "<td>—</td>"}
      ${m.spy_return != null ? cell(m.spy_return, "%", true) : "<td>—</td>"}
      ${m.edge != null ? cell(m.edge, "%", true) : "<td>—</td>"}
      <td>${m.win_rate}%</td>
    </tr>`);
});

const fill = (id, rows) => {
  const tb = document.getElementById(id);
  rows.forEach(r => {
    tb.insertAdjacentHTML("beforeend",
      `<tr><td>${r.rebalance_date}</td><td><strong>${r.ticker}</strong></td>${cell(r.forward_return_pct, "%", true)}</tr>`);
  });
};
fill("winners", DATA.top_winners);
fill("losers", DATA.top_losers);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
