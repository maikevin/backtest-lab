"""Compare 5 variants of the rotating dip-buy strategy.

1. Baseline — symmetric ±10%, no filters
2. Asymmetric — +20% TP / -8% SL
3. Trend Filter — only enter if Close > SMA(200)
4. Sector Filter — only Basic Materials + Energy
5. Combined — all three stacked

Rolling single-position simulation from 2024-01-01 → today.
"""
import io
import json
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from engine import _rsi

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "rotation_compare_report.html")
SECTOR_SOURCE = os.path.join(os.path.dirname(__file__), "sector_report.html")
START = "2023-12-01"
END_TODAY = pd.Timestamp.today().strftime("%Y-%m-%d")
SIM_START = pd.Timestamp("2024-01-01")
INVEST = 100.0
BATCH_SIZE = 50

ALLOWED_SECTORS = {"Basic Materials", "Energy"}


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


def load_sectors():
    """Load sector map from existing sector_report.html."""
    if not os.path.exists(SECTOR_SOURCE):
        print(f"  {SECTOR_SOURCE} not found — sector filter will have empty universe")
        return {}
    with open(SECTOR_SOURCE) as f:
        html = f.read()
    m = re.search(r'const DATA = (\{.*?\});', html, re.DOTALL)
    if not m:
        return {}
    data = json.loads(m.group(1))
    return {r["ticker"]: r.get("sector", "Unknown") for r in data["rows"]}


def simulate(price_matrix, rsi_matrix, sma200_matrix, sectors,
             tp_pct, sl_pct, require_above_sma=False, sector_whitelist=None):
    """Rolling single-position simulation with configurable filters."""
    dates = price_matrix.index
    dates = dates[dates >= SIM_START]

    capital = INVEST
    position = None
    equity_curve = []
    trades = []

    for date in dates:
        if position is not None:
            price = price_matrix.loc[date, position["ticker"]]
            if pd.notna(price):
                pnl = (price / position["entry_price"] - 1)
                exit_reason = None
                if pnl >= tp_pct:
                    exit_reason = "TP"
                elif pnl <= sl_pct:
                    exit_reason = "SL"
                if exit_reason:
                    capital = position["shares"] * float(price)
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

        if position is None and date in rsi_matrix.index:
            rsis_today = rsi_matrix.loc[date]
            oversold = rsis_today[rsis_today < 30].dropna().sort_values()

            for ticker in oversold.index:
                if sector_whitelist is not None and sectors.get(ticker) not in sector_whitelist:
                    continue
                price = price_matrix.loc[date, ticker]
                if pd.isna(price) or price <= 0:
                    continue
                if require_above_sma:
                    sma_val = sma200_matrix.loc[date, ticker] if ticker in sma200_matrix.columns else None
                    if sma_val is None or pd.isna(sma_val) or float(price) <= float(sma_val):
                        continue
                position = {
                    "ticker": ticker,
                    "entry_price": float(price),
                    "entry_date": date,
                    "shares": capital / float(price),
                }
                break

        mtm = capital
        if position is not None:
            p = price_matrix.loc[date, position["ticker"]]
            if pd.notna(p):
                mtm = position["shares"] * float(p)
        equity_curve.append({"date": date.strftime("%Y-%m-%d"), "equity": round(mtm, 2)})

    final = equity_curve[-1]["equity"] if equity_curve else INVEST
    wins = sum(1 for t in trades if t["return_pct"] > 0)
    return {
        "equity_curve": equity_curve,
        "trades": trades,
        "final_value": round(final, 2),
        "total_return_pct": round((final / INVEST - 1) * 100, 2),
        "n_trades": len(trades),
        "n_tp": sum(1 for t in trades if t["exit_reason"] == "TP"),
        "n_sl": sum(1 for t in trades if t["exit_reason"] == "SL"),
        "win_rate": round(wins / max(1, len(trades)) * 100, 1),
    }


def main():
    print("Loading sectors...", flush=True)
    sectors = load_sectors()
    print(f"  {len(sectors)} tickers with sector data, "
          f"{sum(1 for v in sectors.values() if v in ALLOWED_SECTORS)} in whitelist")

    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading prices...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers", flush=True)

    print("Building matrices...", flush=True)
    pm = pd.DataFrame(prices).sort_index()
    rm = pd.DataFrame({t: _rsi(pm[t].dropna(), 14) for t in pm.columns})
    sm = pm.rolling(200).mean()

    # Also fetch SPY for comparison
    print("Fetching SPY benchmark...", flush=True)
    spy = yf.download("SPY", start=SIM_START.strftime("%Y-%m-%d"),
                       end=END_TODAY, auto_adjust=True, progress=False)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    spy_close = spy["Close"]
    spy_start = float(spy_close.iloc[0])
    spy_equity = [{"date": d.strftime("%Y-%m-%d"),
                   "equity": round(INVEST * float(spy_close.loc[d]) / spy_start, 2)}
                  for d in spy_close.index]
    spy_final = spy_equity[-1]["equity"]
    spy_return = round((spy_final / INVEST - 1) * 100, 2)
    print(f"  SPY: ${spy_final} ({spy_return}%)")

    variants = [
        ("Baseline", dict(tp_pct=0.10, sl_pct=-0.10)),
        ("Asymmetric +20/-8", dict(tp_pct=0.20, sl_pct=-0.08)),
        ("Trend Filter (>SMA200)", dict(tp_pct=0.10, sl_pct=-0.10, require_above_sma=True)),
        ("Sector Filter (BM+Energy)", dict(tp_pct=0.10, sl_pct=-0.10, sector_whitelist=ALLOWED_SECTORS)),
        ("Combined (all 3)", dict(tp_pct=0.20, sl_pct=-0.08, require_above_sma=True,
                                   sector_whitelist=ALLOWED_SECTORS)),
    ]

    results = []
    for name, kwargs in variants:
        print(f"\nSimulating: {name}", flush=True)
        res = simulate(pm, rm, sm, sectors, **kwargs)
        res["name"] = name
        results.append(res)
        print(f"  {res['n_trades']} trades, {res['n_tp']} TP / {res['n_sl']} SL, "
              f"win rate {res['win_rate']}%, final ${res['final_value']} ({res['total_return_pct']}%)")

    payload = {
        "sim_start": SIM_START.strftime("%Y-%m-%d"),
        "sim_end": END_TODAY,
        "invest": INVEST,
        "variants": results,
        "spy": {
            "name": "SPY Buy & Hold",
            "equity_curve": spy_equity,
            "final_value": spy_final,
            "total_return_pct": spy_return,
        },
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")

    print(f"\n{'Variant':<30}{'Trades':>8}{'TP/SL':>9}{'Win%':>8}{'Final':>10}{'Return':>10}")
    print("-" * 75)
    for r in results:
        print(f"{r['name']:<30}{r['n_trades']:>8}{r['n_tp']}/{r['n_sl']:>5}{r['win_rate']:>7.1f}%${r['final_value']:>9.2f}{r['total_return_pct']:>9.2f}%")
    print(f"{'SPY Buy & Hold':<30}{'—':>8}{'—':>9}{'—':>8}${spy_final:>9.2f}{spy_return:>9.2f}%")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Rotation Variants</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:20px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:13px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:9px 10px; border-bottom:1px solid #21262d; font-size:12px; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:460px; }
  .winner-row { background:#1a2f1a; }
</style>
</head>
<body>
  <h1>Dip Rotation — 5 Variants Compared</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">Equity curves (all variants + SPY benchmark)</h2>
    <div class="chart-wrap"><canvas id="chart"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Summary</h2>
    <table id="summary">
      <thead><tr>
        <th>Variant</th><th>Trades</th><th>TP</th><th>SL</th><th>Win Rate</th>
        <th>Final Value</th><th>Return</th><th>vs SPY</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#ffd700","#bc8cff","#f0883e","#3fb950"];
const SPY_COLOR = "#f85149";

document.getElementById("sub").textContent =
  `${DATA.sim_start} → ${DATA.sim_end} • $${DATA.invest} starting capital • rolling single position • RSI(14)<30 entry`;

// Find best return for highlighting
const bestReturn = Math.max(...DATA.variants.map(v => v.total_return_pct));

// Summary table
const tb = document.querySelector("#summary tbody");
DATA.variants.forEach((v, i) => {
  const vsSpy = v.total_return_pct - DATA.spy.total_return_pct;
  const isBest = v.total_return_pct === bestReturn;
  tb.insertAdjacentHTML("beforeend",
    `<tr class="${isBest ? 'winner-row' : ''}">
      <td><span style="color:${COLORS[i]}">●</span> ${v.name}${isBest ? ' 🏆' : ''}</td>
      <td>${v.n_trades}</td>
      <td class="pos">${v.n_tp}</td>
      <td class="neg">${v.n_sl}</td>
      <td>${v.win_rate}%</td>
      <td class="${v.final_value >= 100 ? 'pos' : 'neg'}">$${v.final_value}</td>
      <td class="${v.total_return_pct >= 0 ? 'pos' : 'neg'}">${v.total_return_pct.toFixed(2)}%</td>
      <td class="${vsSpy >= 0 ? 'pos' : 'neg'}">${vsSpy >= 0 ? '+' : ''}${vsSpy.toFixed(2)}%</td>
    </tr>`);
});
// SPY row
tb.insertAdjacentHTML("beforeend",
  `<tr style="border-top:2px solid #30363d">
    <td><span style="color:${SPY_COLOR}">●</span> ${DATA.spy.name} (benchmark)</td>
    <td>—</td><td>—</td><td>—</td><td>—</td>
    <td class="pos">$${DATA.spy.final_value}</td>
    <td class="pos">${DATA.spy.total_return_pct.toFixed(2)}%</td>
    <td>—</td>
  </tr>`);

// Equity curve — align all to common date range, use SPY dates as reference
const spyDates = DATA.spy.equity_curve.map(p => p.date);
const spyByDate = Object.fromEntries(DATA.spy.equity_curve.map(p => [p.date, p.equity]));

function alignToSpyDates(curve) {
  const byDate = Object.fromEntries(curve.map(p => [p.date, p.equity]));
  let last = DATA.invest;
  return spyDates.map(d => {
    if (byDate[d] !== undefined) { last = byDate[d]; }
    return last;
  });
}

const stride = Math.max(1, Math.floor(spyDates.length / 600));
const labels = spyDates.filter((_, i) => i % stride === 0);

const datasets = DATA.variants.map((v, i) => ({
  label: v.name,
  data: alignToSpyDates(v.equity_curve).filter((_, j) => j % stride === 0),
  borderColor: COLORS[i],
  borderWidth: 2,
  pointRadius: 0,
  tension: 0,
}));
datasets.push({
  label: "SPY Buy & Hold",
  data: DATA.spy.equity_curve.map(p => p.equity).filter((_, j) => j % stride === 0),
  borderColor: SPY_COLOR,
  borderDash: [5, 5],
  borderWidth: 2,
  pointRadius: 0,
  tension: 0,
});

new Chart(document.getElementById("chart"), {
  type: "line",
  data: { labels, datasets },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { labels: { color: "#e6edf3", boxWidth: 16 } }, title: { display: true, text: "$100 starting capital → final value", color: "#e6edf3" } },
    scales: {
      x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590", callback: v => "$" + v.toFixed(2) }, grid: { color: "#21262d" } },
    },
  },
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
