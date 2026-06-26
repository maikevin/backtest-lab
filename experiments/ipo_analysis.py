"""IPO survival + indicator-timing analysis — all in-memory, no cache files.

Downloads all tickers fresh via yfinance, identifies those that IPO'd inside
the data window (first bar after 2010-02-01), invests $100 at IPO and tracks:
  - current value, all-time peak, days from IPO to peak, drawdown from peak

Then for each indicator strategy, asks: did the strategy preserve peak gains
or ride the stock all the way down with buy-and-hold?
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

from engine import (
    backtest, pos_buy_hold, pos_sma_crossover, pos_rsi_mean_reversion,
    pos_bollinger, pos_rsi2_connors,
)

warnings.filterwarnings("ignore")

OUT = os.path.join(os.path.dirname(__file__), "ipo_report.html")
START = "2010-01-01"
INVEST = 100.0
IPO_CUTOFF = pd.Timestamp("2010-02-01")
BATCH_SIZE = 50

STRATEGIES = {
    "SMA 50/200":     lambda p: pos_sma_crossover(p, 50, 200),
    "SMA 20/50":      lambda p: pos_sma_crossover(p, 20, 50),
    "RSI 14 (30/70)": lambda p: pos_rsi_mean_reversion(p, 14, 30, 70),
    "Bollinger 20/2": lambda p: pos_bollinger(p, 20, 2.0),
    "RSI(2) Connors": lambda p: pos_rsi2_connors(p, 2, 200, 10, 70),
}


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
    tickers = {t.strip().upper() for t in tickers if t and t.replace("-", "").isalpha()}
    return sorted(tickers)


def download_all(tickers):
    all_prices = {}
    n_batches = (len(tickers) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        print(f"  batch {batch_num}/{n_batches} ({len(chunk)} tickers)", flush=True)
        try:
            df = yf.download(
                " ".join(chunk), start=START, auto_adjust=True,
                progress=False, group_by="ticker", threads=True,
            )
            for t in chunk:
                try:
                    sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    close = sub["Close"].dropna()
                    if len(close) >= 250:
                        all_prices[t] = close
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)
    return all_prices


def ipo_stats(ticker, price):
    ipo_date = price.index[0]
    ipo_price = float(price.iloc[0])
    if ipo_price <= 0:
        return None
    shares = INVEST / ipo_price

    current_price = float(price.iloc[-1])
    peak_price = float(price.max())
    peak_date = price.idxmax()

    return {
        "ticker": ticker,
        "ipo_date": ipo_date.strftime("%Y-%m-%d"),
        "ipo_price": round(ipo_price, 2),
        "current_value": round(shares * current_price, 2),
        "peak_value": round(shares * peak_price, 2),
        "current_return_pct": round((current_price / ipo_price - 1) * 100, 1),
        "peak_return_pct": round((peak_price / ipo_price - 1) * 100, 1),
        "drawdown_from_peak_pct": round((current_price / peak_price - 1) * 100, 1),
        "days_to_peak": int((peak_date - ipo_date).days),
        "_peak_date": peak_date,
        "_ipo_date": ipo_date,
    }


def indicator_timing(price, position, peak_date):
    """Did the strategy own the stock at the peak? And what % of peak did it lock in?"""
    if peak_date not in position.index:
        return None
    pos_at_peak = int(position.loc[peak_date])
    held_at_peak = pos_at_peak == 1

    res = backtest(price, position)
    equity = res["equity"]
    bh_equity = (1 + price.pct_change().fillna(0)).cumprod() * 100  # $100 buy-and-hold

    strat_peak = float(equity.max())
    strat_final = float(equity.iloc[-1])
    bh_peak = float(bh_equity.max())
    bh_final = float(bh_equity.iloc[-1])

    # Peak capture: how much of the top did the strategy lock in vs ride down?
    # 1.0 = exited at exact peak. 0.0 = same as B&H (rode it all the way down).
    if bh_peak == bh_final:
        peak_capture = 1.0  # B&H is currently at peak — no top to "catch"
    else:
        # Strategy preserved gains relative to B&H drawdown
        bh_giveback = bh_peak - bh_final
        strat_giveback = strat_peak - strat_final
        peak_capture = max(0.0, min(1.0, 1 - strat_giveback / bh_giveback)) if bh_giveback > 0 else 1.0

    return {
        "held_at_peak": held_at_peak,
        "strat_final": round(strat_final, 2),
        "strat_peak": round(strat_peak, 2),
        "peak_capture": round(peak_capture, 3),
    }


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)} tickers", flush=True)

    print("Downloading prices (in-memory)...", flush=True)
    prices = download_all(tickers)
    print(f"Got data for {len(prices)} tickers", flush=True)

    ipos = []
    for ticker, price in prices.items():
        if price.index[0] < IPO_CUTOFF:
            continue
        s = ipo_stats(ticker, price)
        if s is not None:
            ipos.append(s)

    print(f"Tickers that IPO'd inside window: {len(ipos)}", flush=True)

    if not ipos:
        print("No IPOs found — aborting.")
        return

    # Aggregate IPO survival
    current_values = [r["current_value"] for r in ipos]
    above_ipo = sum(1 for v in current_values if v > INVEST)
    crashed_50 = sum(1 for r in ipos if r["drawdown_from_peak_pct"] <= -50)
    crashed_80 = sum(1 for r in ipos if r["drawdown_from_peak_pct"] <= -80)

    summary = {
        "n_ipos": len(ipos),
        "total_invested": len(ipos) * INVEST,
        "current_total_value": round(sum(current_values), 2),
        "median_current_value": round(float(np.median(current_values)), 2),
        "mean_current_value": round(float(np.mean(current_values)), 2),
        "pct_above_ipo": round(above_ipo / len(ipos) * 100, 1),
        "pct_below_ipo": round((len(ipos) - above_ipo) / len(ipos) * 100, 1),
        "pct_crashed_50_from_peak": round(crashed_50 / len(ipos) * 100, 1),
        "pct_crashed_80_from_peak": round(crashed_80 / len(ipos) * 100, 1),
    }
    print(f"Summary: {summary}", flush=True)

    top_winners = sorted(ipos, key=lambda r: r["current_value"], reverse=True)[:15]
    top_losers = sorted(ipos, key=lambda r: r["current_value"])[:15]
    biggest_giveback = sorted(ipos, key=lambda r: r["drawdown_from_peak_pct"])[:15]

    # Indicator timing test
    print("Testing indicator timing on each IPO...", flush=True)
    indicator_results = {name: [] for name in STRATEGIES}
    for idx, r in enumerate(ipos, 1):
        if idx % 50 == 0:
            print(f"  {idx}/{len(ipos)}", flush=True)
        ticker = r["ticker"]
        price = prices[ticker]
        peak_date = r["_peak_date"]
        for name, builder in STRATEGIES.items():
            try:
                pos = builder(price)
                t = indicator_timing(price, pos, peak_date)
                if t is not None:
                    indicator_results[name].append(t)
            except Exception:
                continue

    indicator_summary = []
    for name, rows in indicator_results.items():
        if not rows:
            continue
        captures = [r["peak_capture"] for r in rows]
        held = sum(1 for r in rows if r["held_at_peak"])
        finals = [r["strat_final"] for r in rows]
        indicator_summary.append({
            "name": name,
            "n": len(rows),
            "mean_peak_capture": round(float(np.mean(captures)), 3),
            "median_peak_capture": round(float(np.median(captures)), 3),
            "pct_held_at_peak": round(held / len(rows) * 100, 1),
            "mean_final_value": round(float(np.mean(finals)), 2),
        })
    indicator_summary.sort(key=lambda r: r["mean_peak_capture"], reverse=True)

    # Strip non-serializable timestamps
    for r in ipos + top_winners + top_losers + biggest_giveback:
        r.pop("_peak_date", None)
        r.pop("_ipo_date", None)

    payload = {
        "summary": summary,
        "top_winners": top_winners,
        "top_losers": top_losers,
        "biggest_giveback": biggest_giveback,
        "indicator_summary": indicator_summary,
        "value_distribution": current_values,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — IPO Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:24px 0 12px; font-size:16px; }
  .sub { color:var(--muted); margin-bottom:24px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .stats-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:16px; margin-bottom:8px; }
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
  .chart-wrap { position:relative; height:280px; }
  .caveat { background:#3a2a14; border-left:3px solid #f0883e; padding:12px 16px; border-radius:6px; margin-bottom:24px; font-size:13px; color:#f0c89e; }
  @media (max-width: 900px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>IPO Analysis — $100 invested at first listing</h1>
  <div class="sub" id="sub"></div>

  <div class="caveat">
    <strong>Survivorship caveat:</strong> Yahoo Finance does not retain data for fully delisted/bankrupt tickers.
    These results only count IPOs that <em>still trade today</em>. The true IPO failure rate is meaningfully higher than shown.
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Survival summary</h2>
    <div class="stats-grid" id="stats"></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Distribution: where is your $100 today?</h2>
    <div class="chart-wrap"><canvas id="hist"></canvas></div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Indicator Timing — did any strategy sell near the peak?</h2>
    <p style="color:var(--muted);font-size:12px;margin:0 0 12px">
      Peak Capture = 1.0 means the strategy locked in gains exactly at the peak.
      0.0 means it rode the stock all the way down with buy-and-hold.
      Higher = better at calling the top.
    </p>
    <table id="indicator-table">
      <thead><tr>
        <th>Strategy</th><th>Tickers</th>
        <th>Mean Peak Capture</th><th>Median</th>
        <th>% Held at Peak</th><th>Mean $ Today</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 style="margin-top:0">🏆 Top 15 Winners</h2>
      <table id="winners">
        <thead><tr><th>Ticker</th><th>IPO Date</th><th>$100 →</th><th>vs Peak</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="panel">
      <h2 style="margin-top:0">💀 Top 15 Disasters (still trading)</h2>
      <table id="losers">
        <thead><tr><th>Ticker</th><th>IPO Date</th><th>$100 →</th><th>vs Peak</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">📉 Biggest "fall from grace" (largest drawdown from peak)</h2>
    <table id="giveback">
      <thead><tr>
        <th>Ticker</th><th>IPO Date</th><th>$100 → Peak</th>
        <th>$100 → Today</th><th>Drawdown from Peak</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#ffd700"];

const s = DATA.summary;
document.getElementById("sub").textContent =
  `${s.n_ipos} IPOs analyzed • $${s.total_invested.toLocaleString()} total invested • $100 each at first listing`;

const stats = [
  { label: "Tickers Analyzed", val: s.n_ipos },
  { label: "Total Invested", val: "$" + s.total_invested.toLocaleString() },
  { label: "Current Total Value", val: "$" + s.current_total_value.toLocaleString(), good: s.current_total_value > s.total_invested },
  { label: "Median $100 →", val: "$" + s.median_current_value, good: s.median_current_value > 100 },
  { label: "% Above IPO", val: s.pct_above_ipo + "%", good: true },
  { label: "% Below IPO", val: s.pct_below_ipo + "%", bad: true },
  { label: "% Crashed >50% from Peak", val: s.pct_crashed_50_from_peak + "%", bad: true },
  { label: "% Crashed >80% from Peak", val: s.pct_crashed_80_from_peak + "%", bad: true },
];
const statsDiv = document.getElementById("stats");
stats.forEach(st => {
  const cls = st.good ? "pos" : st.bad ? "neg" : "";
  statsDiv.insertAdjacentHTML("beforeend",
    `<div class="stat"><div class="label">${st.label}</div><div class="val ${cls}">${st.val}</div></div>`);
});

// Histogram of current values
const buckets = [0, 10, 25, 50, 75, 100, 150, 250, 500, 1000, 2500, 100000];
const labels = ["$0-10","$10-25","$25-50","$50-75","$75-100","$100-150","$150-250","$250-500","$500-1k","$1k-2.5k","$2.5k+"];
const counts = new Array(labels.length).fill(0);
DATA.value_distribution.forEach(v => {
  for (let i = 0; i < buckets.length - 1; i++) {
    if (v >= buckets[i] && v < buckets[i+1]) { counts[i]++; break; }
  }
});
const colors = labels.map(l => l.includes("0-10") || l.includes("10-25") || l.includes("25-50") || l.includes("50-75") || l.includes("75-100") ? "#f85149cc" : "#3fb950cc");

new Chart(document.getElementById("hist"), {
  type: "bar",
  data: { labels, datasets: [{ data: counts, backgroundColor: colors, borderWidth: 0 }] },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      legend: { display: false },
      tooltip: { callbacks: { label: ctx => ctx.parsed.y + " tickers" } },
    },
    scales: {
      x: { ticks: { color: "#7d8590" }, grid: { display: false } },
      y: { ticks: { color: "#7d8590" }, grid: { color: "#21262d" }, title: { display: true, text: "# tickers", color: "#7d8590" } },
    },
  },
});

// Indicator table
const indBody = document.querySelector("#indicator-table tbody");
DATA.indicator_summary.forEach((r, i) => {
  indBody.insertAdjacentHTML("beforeend",
    `<tr>
      <td><span style="color:${COLORS[i % COLORS.length]}">●</span> ${r.name}</td>
      <td>${r.n}</td>
      <td class="${r.mean_peak_capture > 0.5 ? 'pos' : 'neg'}">${r.mean_peak_capture.toFixed(3)}</td>
      <td>${r.median_peak_capture.toFixed(3)}</td>
      <td>${r.pct_held_at_peak}%</td>
      <td>$${r.mean_final_value}</td>
    </tr>`);
});

const fillTable = (id, rows, cols) => {
  const tb = document.querySelector(`#${id} tbody`);
  rows.forEach(r => {
    tb.insertAdjacentHTML("beforeend", "<tr>" + cols.map(c => c(r)).join("") + "</tr>");
  });
};

fillTable("winners", DATA.top_winners, [
  r => `<td>${r.ticker}</td>`,
  r => `<td>${r.ipo_date}</td>`,
  r => `<td class="pos">$${r.current_value.toLocaleString()}</td>`,
  r => `<td>${r.drawdown_from_peak_pct}%</td>`,
]);

fillTable("losers", DATA.top_losers, [
  r => `<td>${r.ticker}</td>`,
  r => `<td>${r.ipo_date}</td>`,
  r => `<td class="${r.current_value < 100 ? 'neg' : 'pos'}">$${r.current_value}</td>`,
  r => `<td class="neg">${r.drawdown_from_peak_pct}%</td>`,
]);

fillTable("giveback", DATA.biggest_giveback, [
  r => `<td>${r.ticker}</td>`,
  r => `<td>${r.ipo_date}</td>`,
  r => `<td class="pos">$${r.peak_value.toLocaleString()}</td>`,
  r => `<td class="${r.current_value < 100 ? 'neg' : ''}">$${r.current_value}</td>`,
  r => `<td class="neg">${r.drawdown_from_peak_pct}%</td>`,
]);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
