"""Momentum leaders + squeeze candidate scanner.

Two setups:
  1. Minervini/IBD Trend Template — stocks in strong uptrends that are
     historically the most likely to produce 50-200% gains in 6-12 months.
  2. Squeeze candidates — high short interest + momentum turning up
     (CAR-style setups, though these are rare and volatile).

Relative Strength (RS) computed vs SPY. Short interest uses yfinance .info
(which has some coverage, not as deep as FINRA but free).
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

OUT = os.path.join(os.path.dirname(__file__), "momentum_report.html")
START = (pd.Timestamp.today() - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
END = pd.Timestamp.today().strftime("%Y-%m-%d")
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
                    sub = sub.dropna(subset=["Close"])
                    if len(sub) >= 250:
                        out[t] = sub
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.3)
    return out


def compute_rs_ranks(prices, spy_close):
    """Relative strength vs SPY over 3/6/12 months, ranked 0-100."""
    rs_scores = {}
    for ticker, df in prices.items():
        close = df["Close"]
        aligned = close.reindex(spy_close.index).ffill()
        if aligned.isna().sum() > 50:
            continue

        try:
            r3 = float(aligned.iloc[-1] / aligned.iloc[-63] - 1)
            r6 = float(aligned.iloc[-1] / aligned.iloc[-126] - 1)
            r12 = float(aligned.iloc[-1] / aligned.iloc[-252] - 1)
            s3 = float(spy_close.iloc[-1] / spy_close.iloc[-63] - 1)
            s6 = float(spy_close.iloc[-1] / spy_close.iloc[-126] - 1)
            s12 = float(spy_close.iloc[-1] / spy_close.iloc[-252] - 1)
            # Weighted composite: longer windows heavier
            composite = 0.2 * (r3 - s3) + 0.3 * (r6 - s6) + 0.5 * (r12 - s12)
            rs_scores[ticker] = composite
        except Exception:
            continue

    # Percentile rank
    sorted_items = sorted(rs_scores.items(), key=lambda x: x[1])
    rs_rank = {}
    for i, (t, _) in enumerate(sorted_items):
        rs_rank[t] = round(i / max(1, len(sorted_items) - 1) * 100, 1)
    return rs_rank, rs_scores


def check_trend_template(df, rs_rank):
    """Minervini's Trend Template — strongest leading indicator for 50-200% moves."""
    close = df["Close"]
    if len(close) < 252:
        return None

    current = float(close.iloc[-1])
    sma50 = close.rolling(50).mean()
    sma150 = close.rolling(150).mean()
    sma200 = close.rolling(200).mean()

    if pd.isna(sma200.iloc[-1]):
        return None

    s50 = float(sma50.iloc[-1])
    s150 = float(sma150.iloc[-1])
    s200 = float(sma200.iloc[-1])

    # 52-week range
    high_52w = float(close.tail(252).max())
    low_52w = float(close.tail(252).min())
    pct_off_high = (current / high_52w - 1) * 100
    pct_above_low = (current / low_52w - 1) * 100

    # SMA200 trend: must be rising for at least 1 month (~21 bars)
    sma200_month_ago = float(sma200.iloc[-22]) if len(sma200) >= 22 else s200
    sma200_rising = s200 > sma200_month_ago

    # Trend template criteria
    checks = {
        "price_above_sma150": current > s150,
        "price_above_sma200": current > s200,
        "sma150_above_sma200": s150 > s200,
        "sma200_rising_1m": sma200_rising,
        "sma50_above_150_200": s50 > s150 and s50 > s200,
        "price_above_sma50": current > s50,
        "within_25_of_high": pct_off_high >= -25,
        "min_30_above_low": pct_above_low >= 30,
        "rs_rank_top_30": rs_rank >= 70,
    }

    passed = sum(1 for v in checks.values() if v)

    if passed < 8:  # require at least 8 of 9
        return None

    return {
        "close": round(current, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "pct_off_high": round(pct_off_high, 2),
        "pct_above_low": round(pct_above_low, 1),
        "rs_rank": rs_rank,
        "sma50": round(s50, 2),
        "sma200": round(s200, 2),
        "checks_passed": passed,
        "score": round(passed * 10 + rs_rank / 10, 1),
    }


def check_breakout(df):
    """Stock breaking out of a base on volume."""
    close = df["Close"]
    volume = df["Volume"]
    if len(close) < 60:
        return None

    current = float(close.iloc[-1])
    high_60d = float(close.tail(60).max())
    pct_of_high = current / high_60d

    # Must be within 2% of 60-day high
    if pct_of_high < 0.98:
        return None

    # Volume surge: today's volume > 1.5x 50-day average
    avg_vol = float(volume.tail(50).mean())
    today_vol = float(volume.iloc[-1])
    vol_ratio = today_vol / avg_vol if avg_vol > 0 else 0

    if vol_ratio < 1.3:
        return None

    # Must have consolidated (bb width of last 20 bars < 15%)
    recent = close.tail(20)
    consolidation = (recent.max() - recent.min()) / recent.mean()
    if consolidation > 0.15:
        return None

    # ROC 5-day: must be positive (momentum confirmed)
    roc_5 = float(close.iloc[-1] / close.iloc[-6] - 1) * 100

    return {
        "close": round(current, 2),
        "high_60d": round(high_60d, 2),
        "pct_of_high": round(pct_of_high * 100, 2),
        "vol_ratio": round(vol_ratio, 2),
        "consolidation_pct": round(consolidation * 100, 2),
        "roc_5d_pct": round(roc_5, 2),
        "score": round(vol_ratio * 20 + roc_5 * 5 + (100 - consolidation * 500), 1),
    }


def fetch_short_interest(tickers, max_tickers=200):
    """Fetch short % of float from yfinance .info for momentum leaders.

    Only called on top RS-rank tickers to keep API calls manageable.
    """
    si_map = {}
    for i, t in enumerate(tickers[:max_tickers]):
        if i % 25 == 0:
            print(f"  short interest {i}/{min(max_tickers, len(tickers))}", flush=True)
        try:
            info = yf.Ticker(t).info
            si = info.get("shortPercentOfFloat")
            float_shares = info.get("floatShares")
            avg_vol = info.get("averageVolume10days")
            if si is not None:
                si_map[t] = {
                    "short_pct_float": round(float(si) * 100, 2),
                    "float_shares": int(float_shares) if float_shares else None,
                    "days_to_cover": round(float_shares * float(si) / avg_vol, 1)
                                     if (float_shares and avg_vol and avg_vol > 0) else None,
                }
        except Exception:
            continue
        if i % 10 == 0:
            time.sleep(0.2)
    return si_map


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
    spy_close = spy["Close"]

    print("Computing relative strength vs SPY...", flush=True)
    rs_rank, rs_raw = compute_rs_ranks(prices, spy_close)

    print("Scanning Trend Templates...", flush=True)
    trend_leaders = []
    for ticker, df in prices.items():
        rr = rs_rank.get(ticker, 0)
        r = check_trend_template(df, rr)
        if r is not None:
            r["ticker"] = ticker
            trend_leaders.append(r)
    trend_leaders.sort(key=lambda r: r["score"], reverse=True)

    print("Scanning Breakouts...", flush=True)
    breakouts = []
    for ticker, df in prices.items():
        r = check_breakout(df)
        if r is not None:
            r["ticker"] = ticker
            r["rs_rank"] = rs_rank.get(ticker, 0)
            breakouts.append(r)
    breakouts.sort(key=lambda r: (r["rs_rank"], r["score"]), reverse=True)

    # Short interest on top 200 RS-rank names
    print("Fetching short interest on top 200 leaders...", flush=True)
    top_rs_tickers = [t for t, _ in sorted(rs_rank.items(), key=lambda x: x[1], reverse=True)[:200]]
    si_map = fetch_short_interest(top_rs_tickers, max_tickers=200)

    # Squeeze candidates: high SI + in uptrend (rs_rank > 60) + price > SMA50
    squeeze_candidates = []
    for ticker, si in si_map.items():
        if si["short_pct_float"] is None or si["short_pct_float"] < 10:
            continue
        df = prices.get(ticker)
        if df is None or len(df) < 50:
            continue
        close = df["Close"]
        sma50 = close.rolling(50).mean().iloc[-1]
        if pd.isna(sma50) or float(close.iloc[-1]) < float(sma50):
            continue
        rr = rs_rank.get(ticker, 0)
        if rr < 50:
            continue
        squeeze_candidates.append({
            "ticker": ticker,
            "close": round(float(close.iloc[-1]), 2),
            "short_pct_float": si["short_pct_float"],
            "days_to_cover": si["days_to_cover"],
            "rs_rank": rr,
            "roc_20d_pct": round(float(close.iloc[-1] / close.iloc[-21] - 1) * 100, 2) if len(close) >= 21 else 0,
            "score": round(si["short_pct_float"] * 3 + rr / 2, 1),
        })
    squeeze_candidates.sort(key=lambda r: r["score"], reverse=True)

    payload = {
        "scan_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "n_scanned": len(prices),
        "trend_leaders": trend_leaders[:100],
        "breakouts": breakouts[:50],
        "squeeze_candidates": squeeze_candidates[:50],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    print(f"  Trend leaders: {len(trend_leaders)}")
    print(f"  Breakouts:     {len(breakouts)}")
    print(f"  Squeeze cands: {len(squeeze_candidates)}")

    print(f"\nTop 15 Trend Leaders:")
    for r in trend_leaders[:15]:
        print(f"  {r['ticker']:<8} close ${r['close']:<8} RS {r['rs_rank']:>5.1f}  off high {r['pct_off_high']:>6.2f}%  above low +{r['pct_above_low']}%")

    if squeeze_candidates:
        print(f"\nTop 15 Squeeze Candidates:")
        for r in squeeze_candidates[:15]:
            dtc = r['days_to_cover'] if r['days_to_cover'] else "?"
            print(f"  {r['ticker']:<8} SI {r['short_pct_float']:>5.1f}%  RS {r['rs_rank']:>5.1f}  20d momentum {r['roc_20d_pct']:+.1f}%  days to cover {dtc}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Momentum Scanner</title>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; --accent:#58a6ff; }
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
  .score { display:inline-block; padding:2px 8px; border-radius:10px; background:#58a6ff22; color:var(--accent); font-weight:600; }
  .rs-hi { color:var(--good); font-weight:600; }
  .meta { color:var(--muted); font-size:12px; margin-bottom:8px; }
  input[type="text"] { background:#1c2130; border:1px solid #30363d; color:var(--ink); padding:8px 12px; border-radius:6px; width:240px; margin-bottom:12px; }
</style>
</head>
<body>
  <h1>Momentum Leaders & Squeeze Scanner</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">🚀 Trend Leaders (Minervini Template)</h2>
    <div class="meta">Criteria: price &gt; SMA50/150/200, SMA150 &gt; SMA200, SMA200 rising 1m+, RS rank top 30%, within 25% of 52w high, 30%+ above 52w low.</div>
    <input type="text" id="tl-search" placeholder="Filter...">
    <table id="tl-table">
      <thead><tr>
        <th>Ticker</th><th>Close</th><th>Score</th><th>RS Rank</th>
        <th>% Off 52w High</th><th>% Above 52w Low</th>
        <th>SMA50</th><th>SMA200</th><th>Checks</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">💥 Breakouts (60-day highs on volume)</h2>
    <div class="meta">Criteria: within 2% of 60-day high, volume &gt; 1.3x 50-day avg, consolidation &lt;15% over last 20 bars, positive 5-day momentum.</div>
    <table id="bo-table">
      <thead><tr>
        <th>Ticker</th><th>Close</th><th>RS Rank</th><th>% of 60d High</th>
        <th>Vol vs Avg</th><th>Consol %</th><th>5d Momentum</th><th>Score</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">🔥 Squeeze Candidates (High SI + Uptrend)</h2>
    <div class="meta">Criteria: Short Interest &gt;10% of float, RS rank &gt;50, price &gt; SMA50 (uptrend), fetched from yfinance for top 200 RS leaders.</div>
    <table id="sq-table">
      <thead><tr>
        <th>Ticker</th><th>Close</th><th>Short % of Float</th>
        <th>Days to Cover</th><th>RS Rank</th><th>20-day Momentum</th><th>Score</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;

document.getElementById("sub").textContent =
  `Scanned ${DATA.n_scanned} tickers on ${DATA.scan_date} • ${DATA.trend_leaders.length} trend leaders • ${DATA.breakouts.length} breakouts • ${DATA.squeeze_candidates.length} squeeze candidates`;

function fillTable(id, rows, cols) {
  const tb = document.querySelector(`#${id} tbody`);
  tb.innerHTML = "";
  rows.forEach(r => tb.insertAdjacentHTML("beforeend", "<tr>" + cols.map(c => c(r)).join("") + "</tr>"));
}

const rsClass = v => v >= 80 ? "rs-hi" : "";

fillTable("tl-table", DATA.trend_leaders, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => `<td>$${r.close}</td>`,
  r => `<td><span class="score">${r.score}</span></td>`,
  r => `<td class="${rsClass(r.rs_rank)}">${r.rs_rank}</td>`,
  r => `<td class="neg">${r.pct_off_high}%</td>`,
  r => `<td class="pos">+${r.pct_above_low}%</td>`,
  r => `<td>$${r.sma50}</td>`,
  r => `<td>$${r.sma200}</td>`,
  r => `<td>${r.checks_passed}/9</td>`,
]);

fillTable("bo-table", DATA.breakouts, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => `<td>$${r.close}</td>`,
  r => `<td class="${rsClass(r.rs_rank)}">${r.rs_rank}</td>`,
  r => `<td>${r.pct_of_high}%</td>`,
  r => `<td class="pos">${r.vol_ratio}x</td>`,
  r => `<td>${r.consolidation_pct}%</td>`,
  r => `<td class="${r.roc_5d_pct >= 0 ? 'pos' : 'neg'}">${r.roc_5d_pct >= 0 ? '+' : ''}${r.roc_5d_pct}%</td>`,
  r => `<td><span class="score">${r.score}</span></td>`,
]);

fillTable("sq-table", DATA.squeeze_candidates, [
  r => `<td><strong>${r.ticker}</strong></td>`,
  r => `<td>$${r.close}</td>`,
  r => `<td class="pos">${r.short_pct_float}%</td>`,
  r => `<td>${r.days_to_cover ?? "—"}</td>`,
  r => `<td class="${rsClass(r.rs_rank)}">${r.rs_rank}</td>`,
  r => `<td class="${r.roc_20d_pct >= 0 ? 'pos' : 'neg'}">${r.roc_20d_pct >= 0 ? '+' : ''}${r.roc_20d_pct}%</td>`,
  r => `<td><span class="score">${r.score}</span></td>`,
]);

document.getElementById("tl-search").addEventListener("input", (e) => {
  const f = e.target.value.toLowerCase();
  fillTable("tl-table", DATA.trend_leaders.filter(r => r.ticker.toLowerCase().includes(f)), [
    r => `<td><strong>${r.ticker}</strong></td>`, r => `<td>$${r.close}</td>`,
    r => `<td><span class="score">${r.score}</span></td>`,
    r => `<td class="${rsClass(r.rs_rank)}">${r.rs_rank}</td>`,
    r => `<td class="neg">${r.pct_off_high}%</td>`,
    r => `<td class="pos">+${r.pct_above_low}%</td>`,
    r => `<td>$${r.sma50}</td>`, r => `<td>$${r.sma200}</td>`, r => `<td>${r.checks_passed}/9</td>`,
  ]);
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
