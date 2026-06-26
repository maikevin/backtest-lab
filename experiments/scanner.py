"""Setup scanner — finds sideways consolidations and 200 EMA bounces.

Runs over the universe in-memory, no file caching.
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

OUT = os.path.join(os.path.dirname(__file__), "scanner_report.html")
START = (pd.Timestamp.today() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
END = pd.Timestamp.today().strftime("%Y-%m-%d")
BATCH_SIZE = 50

# Sideways criteria
SIDEWAYS_BB_WIDTH_MAX = 0.10     # Bollinger width < 10% of price
SIDEWAYS_ATR_PCT_MAX = 0.02      # ATR/price < 2%
SIDEWAYS_SLOPE_MAX = 0.0005      # SMA200 slope |d%/day| < 0.05%

# 200 EMA bounce criteria
BOUNCE_TOUCH_LOOKBACK = 15       # must have touched within last 15 bars
BOUNCE_TOUCH_DIST = 0.02         # within 2% of EMA200
BOUNCE_EMA_RISING_BARS = 20      # EMA200 must be rising over last N bars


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


def compute_features(df):
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    # Moving averages
    sma200 = close.rolling(200).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    sma50 = close.rolling(50).mean()

    # Bollinger bands (20-day, 2 std)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid

    # ATR (14-day)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_pct = atr / close

    return {
        "close": close, "high": high, "low": low,
        "sma200": sma200, "ema200": ema200, "sma50": sma50,
        "bb_width": bb_width, "bb_upper": bb_upper, "bb_lower": bb_lower, "bb_mid": bb_mid,
        "atr": atr, "atr_pct": atr_pct,
    }


def check_sideways(f):
    if len(f["close"]) < 200:
        return None
    close = float(f["close"].iloc[-1])
    bb_width = float(f["bb_width"].iloc[-1]) if not pd.isna(f["bb_width"].iloc[-1]) else None
    atr_pct = float(f["atr_pct"].iloc[-1]) if not pd.isna(f["atr_pct"].iloc[-1]) else None
    sma200 = f["sma200"]

    if bb_width is None or atr_pct is None:
        return None

    # SMA200 slope over last 20 bars (% per day)
    recent = sma200.dropna().tail(20)
    if len(recent) < 20:
        return None
    slope_pct = (float(recent.iloc[-1]) / float(recent.iloc[0]) - 1) / 20

    if bb_width > SIDEWAYS_BB_WIDTH_MAX:
        return None
    if atr_pct > SIDEWAYS_ATR_PCT_MAX:
        return None
    if abs(slope_pct) > SIDEWAYS_SLOPE_MAX:
        return None

    # Quality score: tighter is better
    score = 100 * (1 - bb_width / SIDEWAYS_BB_WIDTH_MAX) * 0.5 + \
            100 * (1 - atr_pct / SIDEWAYS_ATR_PCT_MAX) * 0.3 + \
            100 * (1 - abs(slope_pct) / SIDEWAYS_SLOPE_MAX) * 0.2

    # Distance from upper/lower band as "position in range"
    bb_upper = float(f["bb_upper"].iloc[-1])
    bb_lower = float(f["bb_lower"].iloc[-1])
    range_pos = (close - bb_lower) / (bb_upper - bb_lower) if bb_upper > bb_lower else 0.5

    return {
        "close": round(close, 2),
        "bb_width_pct": round(bb_width * 100, 2),
        "atr_pct": round(atr_pct * 100, 2),
        "slope_daily_pct": round(slope_pct * 100, 3),
        "range_position": round(float(range_pos), 2),
        "bb_upper": round(bb_upper, 2),
        "bb_lower": round(bb_lower, 2),
        "score": round(float(score), 1),
    }


def check_ema200_bounce(f):
    close = f["close"]
    ema200 = f["ema200"]
    if len(close) < 250:
        return None

    current = float(close.iloc[-1])
    ema_now = float(ema200.iloc[-1])
    if ema_now <= 0:
        return None

    pct_above_ema = (current / ema_now - 1)

    # Must be above EMA
    if pct_above_ema <= 0:
        return None
    # Must be within reasonable range (not already 10%+ above)
    if pct_above_ema > 0.08:
        return None

    # Must have touched within last N bars
    recent_closes = close.tail(BOUNCE_TOUCH_LOOKBACK)
    recent_emas = ema200.tail(BOUNCE_TOUCH_LOOKBACK)
    touches = recent_closes / recent_emas - 1
    min_dist = float(touches.abs().min())
    if min_dist > BOUNCE_TOUCH_DIST:
        return None

    # EMA must be rising over last N bars
    ema_slope = float(ema200.iloc[-1] / ema200.iloc[-BOUNCE_EMA_RISING_BARS] - 1)
    if ema_slope <= 0:
        return None

    # Momentum: today's close > yesterday's close
    today_up = float(close.iloc[-1]) > float(close.iloc[-2])

    # Score: closer touch + higher ema slope + momentum = better
    touch_score = 100 * (1 - min_dist / BOUNCE_TOUCH_DIST)
    slope_score = min(100, ema_slope * 5000)  # scale
    momentum_score = 100 if today_up else 50

    score = touch_score * 0.4 + slope_score * 0.4 + momentum_score * 0.2

    # How many days ago was the touch
    touch_idx = touches.abs().idxmin()
    days_since_touch = (close.index[-1] - touch_idx).days

    return {
        "close": round(current, 2),
        "ema200": round(ema_now, 2),
        "pct_above_ema": round(pct_above_ema * 100, 2),
        "min_touch_dist_pct": round(min_dist * 100, 2),
        "days_since_touch": int(days_since_touch),
        "ema_slope_pct": round(ema_slope * 100, 2),
        "today_up": today_up,
        "score": round(float(score), 1),
    }


def main():
    print("Fetching universe...", flush=True)
    tickers = fetch_universe()
    print(f"Universe: {len(tickers)}", flush=True)

    print("Downloading ~400 days of data...", flush=True)
    prices = download_all(tickers)
    print(f"Got {len(prices)} tickers", flush=True)

    sideways = []
    bounces = []

    print("Scanning...", flush=True)
    for ticker, df in prices.items():
        try:
            f = compute_features(df)
            s = check_sideways(f)
            if s is not None:
                s["ticker"] = ticker
                sideways.append(s)
            b = check_ema200_bounce(f)
            if b is not None:
                b["ticker"] = ticker
                bounces.append(b)
        except Exception:
            continue

    sideways.sort(key=lambda r: r["score"], reverse=True)
    bounces.sort(key=lambda r: r["score"], reverse=True)

    payload = {
        "scan_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "n_scanned": len(prices),
        "sideways": sideways,
        "bounces": bounces,
        "thresholds": {
            "bb_width_max_pct": SIDEWAYS_BB_WIDTH_MAX * 100,
            "atr_pct_max": SIDEWAYS_ATR_PCT_MAX * 100,
            "slope_max_pct": SIDEWAYS_SLOPE_MAX * 100,
            "touch_lookback_bars": BOUNCE_TOUCH_LOOKBACK,
            "touch_dist_pct": BOUNCE_TOUCH_DIST * 100,
        },
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    print(f"  Sideways setups: {len(sideways)}")
    print(f"  EMA200 bounces:  {len(bounces)}")

    print(f"\nTop 10 sideways:")
    for s in sideways[:10]:
        print(f"  {s['ticker']:<8} score {s['score']:>6.1f}  BB width {s['bb_width_pct']}%  ATR {s['atr_pct']}%  slope {s['slope_daily_pct']}%/d  range pos {s['range_position']}")
    print(f"\nTop 10 EMA200 bounces:")
    for b in bounces[:10]:
        print(f"  {b['ticker']:<8} score {b['score']:>6.1f}  +{b['pct_above_ema']}% above EMA  touch {b['days_since_touch']}d ago  EMA slope {b['ema_slope_pct']}%")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Setup Scanner</title>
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
  .grid-2 { display:grid; grid-template-columns: 1fr; gap:20px; }
  input[type="text"] { background:#1c2130; border:1px solid #30363d; color:var(--ink); padding:8px 12px; border-radius:6px; width:240px; margin-bottom:12px; }
  .meta { color:var(--muted); font-size:12px; margin-bottom:8px; }
</style>
</head>
<body>
  <h1>Setup Scanner</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <h2 style="margin-top:0">📐 Sideways Consolidations <span id="sw-count" class="meta"></span></h2>
    <div class="meta" id="sw-meta"></div>
    <input type="text" id="sw-search" placeholder="Filter...">
    <table id="sw-table">
      <thead><tr>
        <th>Ticker</th><th>Close</th><th>Score</th>
        <th>BB Width</th><th>ATR %</th><th>Slope/day</th>
        <th>BB Lower</th><th>BB Upper</th><th>Range Pos</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">📈 200 EMA Bounces <span id="bn-count" class="meta"></span></h2>
    <div class="meta" id="bn-meta"></div>
    <input type="text" id="bn-search" placeholder="Filter...">
    <table id="bn-table">
      <thead><tr>
        <th>Ticker</th><th>Close</th><th>Score</th>
        <th>EMA200</th><th>% Above EMA</th>
        <th>Touch Dist</th><th>Days Since Touch</th>
        <th>EMA Slope</th><th>Today Up?</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const T = DATA.thresholds;

document.getElementById("sub").textContent =
  `Scanned ${DATA.n_scanned} tickers on ${DATA.scan_date} • ${DATA.sideways.length} sideways setups • ${DATA.bounces.length} EMA200 bounces`;

document.getElementById("sw-meta").textContent =
  `Criteria: Bollinger width < ${T.bb_width_max_pct}% • ATR% < ${T.atr_pct_max}% • |SMA200 slope| < ${T.slope_max_pct}%/day`;
document.getElementById("bn-meta").textContent =
  `Criteria: touched within ${T.touch_dist_pct}% of 200 EMA in last ${T.touch_lookback_bars} bars • now above EMA • EMA rising`;

document.getElementById("sw-count").textContent = `(${DATA.sideways.length} total)`;
document.getElementById("bn-count").textContent = `(${DATA.bounces.length} total)`;

function fillSideways(rows) {
  const tb = document.querySelector("#sw-table tbody");
  tb.innerHTML = "";
  rows.forEach(r => {
    tb.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        <td>$${r.close}</td>
        <td><span class="score">${r.score}</span></td>
        <td>${r.bb_width_pct}%</td>
        <td>${r.atr_pct}%</td>
        <td>${r.slope_daily_pct}%</td>
        <td>$${r.bb_lower}</td>
        <td>$${r.bb_upper}</td>
        <td>${r.range_position}</td>
      </tr>`);
  });
}

function fillBounces(rows) {
  const tb = document.querySelector("#bn-table tbody");
  tb.innerHTML = "";
  rows.forEach(r => {
    tb.insertAdjacentHTML("beforeend",
      `<tr>
        <td><strong>${r.ticker}</strong></td>
        <td>$${r.close}</td>
        <td><span class="score">${r.score}</span></td>
        <td>$${r.ema200}</td>
        <td class="pos">+${r.pct_above_ema}%</td>
        <td>${r.min_touch_dist_pct}%</td>
        <td>${r.days_since_touch}</td>
        <td class="${r.ema_slope_pct >= 0 ? 'pos' : 'neg'}">${r.ema_slope_pct}%</td>
        <td class="${r.today_up ? 'pos' : 'neg'}">${r.today_up ? '✓' : '✗'}</td>
      </tr>`);
  });
}

fillSideways(DATA.sideways);
fillBounces(DATA.bounces);

document.getElementById("sw-search").addEventListener("input", (e) => {
  const f = e.target.value.toLowerCase();
  fillSideways(DATA.sideways.filter(r => r.ticker.toLowerCase().includes(f)));
});
document.getElementById("bn-search").addEventListener("input", (e) => {
  const f = e.target.value.toLowerCase();
  fillBounces(DATA.bounces.filter(r => r.ticker.toLowerCase().includes(f)));
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
