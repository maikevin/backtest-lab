"""VWAP trend-follow backtest on 5m bars, split by PST sessions.

VWAP is computed per session, resetting at the first bar of each calendar-day
session window.

Rules (long only):
  - BUY  when close crosses ABOVE VWAP (bullish confirmation).
  - SELL when close crosses BELOW VWAP (lost bid).
  - Force-exit at session end + 10 min.
  - Each buy->sell = one trade. Win if exit > entry.
"""
import json
import os

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(__file__)
CACHE = os.path.join(HERE, "cache")
EXPORTS = os.path.join(HERE, "exports")
OUT_HTML = os.path.join(EXPORTS, "vwap_session_report.html")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(EXPORTS, exist_ok=True)

PST = "America/Los_Angeles"
DAYS = 59

SESSIONS = {
    "day":       {"ticker": "SPY",  "start": 6 * 60,  "end": 13 * 60, "force_exit": 13 * 60 + 10},
    "evening":   {"ticker": "ES=F", "start": 15 * 60, "end": 24 * 60, "force_exit": 24 * 60 + 10},
    "overnight": {"ticker": "ES=F", "start": 0,       "end": 6 * 60,  "force_exit": 6 * 60 + 10},
}

SPY_TO_ES = 10.0
CONTRACTS = {"1_MES": 5, "3_MES": 15, "5_MES": 25, "1_ES": 50}

BLACKOUT = []
TITLE_SUFFIX = ""


def in_blackout(ts: pd.Timestamp) -> bool:
    if not BLACKOUT:
        return False
    m = ts.hour * 60 + ts.minute
    return any(start <= m < end for start, end in BLACKOUT)


def load_5m(ticker: str) -> pd.DataFrame:
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=DAYS)
    path = os.path.join(CACHE, f"{ticker.replace('=','_')}_5m_{start.date()}_{end.date()}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = yf.download(
        ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
        interval="5m", prepost=True, auto_adjust=True, progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(PST)
    df.to_parquet(path)
    return df


def in_session(ts: pd.Timestamp, start_min: int, end_min: int) -> bool:
    m = ts.hour * 60 + ts.minute
    return start_min <= m < end_min


def force_close_by(entry_ts: pd.Timestamp, cfg: dict) -> pd.Timestamp:
    force_min = cfg["force_exit"]
    end_min = cfg["end"]
    base_date = entry_ts.normalize()
    if end_min >= 24 * 60:
        base_date = base_date + pd.Timedelta(days=1)
        force_min = force_min - 24 * 60
    hh, mm = divmod(force_min, 60)
    return base_date.replace(hour=hh, minute=mm)


def pst_wall_seconds(ts: pd.Timestamp) -> int:
    return int(ts.timestamp()) + int(ts.utcoffset().total_seconds())


def compute_session_vwap(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """VWAP reset at start of each calendar-day's session window.

    Bars outside the session window get NaN. VWAP resets at the first bar
    with the date inside the window.
    """
    mask = df.index.map(lambda ts: in_session(ts, cfg["start"], cfg["end"]))
    sub = df[mask].copy()
    if sub.empty:
        return pd.Series(index=df.index, dtype=float)
    tpv = (sub["High"] + sub["Low"] + sub["Close"]) / 3
    sub["pv"] = tpv * sub["Volume"]
    sub["session_day"] = sub.index.date
    cum_pv = sub.groupby("session_day")["pv"].cumsum()
    cum_vol = sub.groupby("session_day")["Volume"].cumsum()
    vwap_sub = cum_pv / cum_vol.replace(0, np.nan)
    out = pd.Series(index=df.index, dtype=float)
    out.loc[vwap_sub.index] = vwap_sub.values
    return out


def simulate_session(df: pd.DataFrame, vwap: pd.Series, cfg: dict) -> list:
    close = df["Close"]
    prev_close = close.shift(1)
    prev_vwap = vwap.shift(1)

    cross_above = (close > vwap) & (prev_close <= prev_vwap)
    cross_below = (close < vwap) & (prev_close >= prev_vwap)

    trades = []
    in_position = False
    entry_px = 0.0
    entry_time = None
    must_close_by = None

    for ts, px in close.items():
        if pd.isna(px):
            continue

        # Force-exit must run regardless of session window / VWAP availability
        if in_position and must_close_by is not None and ts >= must_close_by:
            trades.append({
                "entry_time": entry_time.isoformat(),
                "exit_time": ts.isoformat(),
                "entry": float(entry_px),
                "exit": float(px),
                "ret_pct": float((px / entry_px - 1) * 100),
                "reason": "force_exit",
            })
            in_position = False
            entry_time = None
            must_close_by = None
            continue

        # Signal evaluation needs VWAP (implies in-session)
        if pd.isna(vwap.loc[ts]):
            continue
        in_win = in_session(ts, cfg["start"], cfg["end"])
        if not in_win:
            continue

        if in_position and bool(cross_below.loc[ts]):
            trades.append({
                "entry_time": entry_time.isoformat(),
                "exit_time": ts.isoformat(),
                "entry": float(entry_px),
                "exit": float(px),
                "ret_pct": float((px / entry_px - 1) * 100),
                "reason": "cross_below_vwap",
            })
            in_position = False
            entry_time = None
            must_close_by = None
            continue

        if (not in_position) and bool(cross_above.loc[ts]) and not in_blackout(ts):
            in_position = True
            entry_px = float(px)
            entry_time = ts
            must_close_by = force_close_by(ts, cfg)

    if in_position:
        last_ts = close.index[-1]
        last_px = float(close.iloc[-1])
        trades.append({
            "entry_time": entry_time.isoformat(),
            "exit_time": last_ts.isoformat(),
            "entry": float(entry_px),
            "exit": last_px,
            "ret_pct": float((last_px / entry_px - 1) * 100),
            "reason": "eod_data",
        })

    return trades


def session_ohlc(df: pd.DataFrame, cfg: dict) -> list:
    mask = df.index.map(lambda ts: in_session(ts, cfg["start"], cfg["end"]))
    sub = df[mask]
    out, seen = [], set()
    for ts, row in sub.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        if any(pd.isna(v) for v in (o, h, l, c)):
            continue
        t = pst_wall_seconds(ts)
        if t in seen:
            continue
        seen.add(t)
        out.append({"time": t, "open": float(o), "high": float(h), "low": float(l), "close": float(c)})
    out.sort(key=lambda r: r["time"])
    return out


def session_vwap_line(df: pd.DataFrame, vwap: pd.Series, cfg: dict) -> list:
    mask = df.index.map(lambda ts: in_session(ts, cfg["start"], cfg["end"]))
    sub = vwap[mask]
    out, seen = [], set()
    for ts, v in sub.items():
        if pd.isna(v):
            continue
        t = pst_wall_seconds(ts)
        if t in seen:
            continue
        seen.add(t)
        out.append({"time": t, "value": float(v)})
    out.sort(key=lambda r: r["time"])
    return out


def trade_markers(trades: list) -> list:
    markers = []
    for t in trades:
        et = pd.Timestamp(t["entry_time"])
        xt = pd.Timestamp(t["exit_time"])
        profit = t["ret_pct"] >= 0
        markers.append({
            "time": pst_wall_seconds(et), "position": "belowBar",
            "color": "#1a7f37", "shape": "arrowUp",
            "text": f"BUY {t['entry']:.2f}",
        })
        markers.append({
            "time": pst_wall_seconds(xt), "position": "aboveBar",
            "color": "#1a7f37" if profit else "#c23030", "shape": "arrowDown",
            "text": f"SELL {t['exit']:.2f} ({t['ret_pct']:+.2f}%)",
        })
    markers.sort(key=lambda m: m["time"])
    return markers


def es_points(t: dict, ticker: str) -> float:
    pts = t["exit"] - t["entry"]
    return pts * SPY_TO_ES if ticker == "SPY" else pts


def stats(trades: list, ticker: str) -> dict:
    if not trades:
        return {"n": 0, "win_rate": 0, "avg_win": 0, "avg_loss": 0, "total_ret_pct": 0,
                "best": 0, "worst": 0, "forced": 0, "total_es_points": 0,
                "pnl_usd": {k: 0.0 for k in CONTRACTS}}
    rets = np.array([t["ret_pct"] for t in trades])
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    forced = sum(1 for t in trades if t["reason"] == "force_exit")
    total_es_pts = sum(es_points(t, ticker) for t in trades)
    pnl = {k: round(total_es_pts * dv, 2) for k, dv in CONTRACTS.items()}
    return {
        "n": len(trades),
        "win_rate": round(len(wins) / len(trades) * 100, 2),
        "avg_win": round(float(wins.mean()), 3) if len(wins) else 0,
        "avg_loss": round(float(losses.mean()), 3) if len(losses) else 0,
        "total_ret_pct": round(float(rets.sum()), 3),
        "best": round(float(rets.max()), 3),
        "worst": round(float(rets.min()), 3),
        "forced": forced,
        "total_es_points": round(total_es_pts, 2),
        "pnl_usd": pnl,
    }


def run():
    results = {}
    data_by_ticker = {}
    for name, cfg in SESSIONS.items():
        t = cfg["ticker"]
        if t not in data_by_ticker:
            print(f"Loading {t} 5m bars...")
            data_by_ticker[t] = load_5m(t)

    for name, cfg in SESSIONS.items():
        df = data_by_ticker[cfg["ticker"]]
        vwap = compute_session_vwap(df, cfg)
        trades = simulate_session(df, vwap, cfg)
        for t in trades:
            t["es_points"] = round(es_points(t, cfg["ticker"]), 3)
            t["pnl_1_mes"] = round(t["es_points"] * 5, 2)
        s = stats(trades, cfg["ticker"])
        bars = session_ohlc(df, cfg)
        vwap_data = session_vwap_line(df, vwap, cfg)
        markers = trade_markers(trades)
        date_range = (
            f"{pd.Timestamp(bars[0]['time'], unit='s').strftime('%Y-%m-%d')} → "
            f"{pd.Timestamp(bars[-1]['time'], unit='s').strftime('%Y-%m-%d')}"
        ) if bars else "no data"
        results[name] = {
            "ticker": cfg["ticker"],
            "window_pst": f"{cfg['start']//60:02d}:{cfg['start']%60:02d}-{cfg['end']//60 % 24:02d}:{cfg['end']%60:02d}",
            "force_exit_pst": f"{cfg['force_exit']//60 % 24:02d}:{cfg['force_exit']%60:02d}",
            "date_range": date_range,
            "stats": s,
            "trades": trades,
            "bars": bars,
            "vwap": vwap_data,
            "markers": markers,
        }
        print(f"\n[{name}] {cfg['ticker']} — {s['n']} trades, "
              f"win rate {s['win_rate']}%, total {s['total_ret_pct']}%, "
              f"forced-exit {s['forced']}")

    sample = next(iter(data_by_ticker.values()))
    results["_meta"] = {
        "data_start": sample.index.min().isoformat(),
        "data_end": sample.index.max().isoformat(),
        "bars": len(sample),
    }
    write_report(results)
    return results


def write_report(results: dict):
    meta = results.pop("_meta")
    chart_payload, rows = {}, []
    for name, r in results.items():
        s = r["stats"]
        chart_payload[name] = {"bars": r["bars"], "vwap": r["vwap"], "markers": r["markers"]}
        trade_rows = ''.join(
            f'<tr><td>{t["entry_time"][:16]}</td><td>{t["exit_time"][:16]}</td>'
            f'<td>{t["entry"]:.2f}</td><td>{t["exit"]:.2f}</td>'
            f'<td class="{"pos" if t["ret_pct"]>=0 else "neg"}">{t["ret_pct"]:.3f}%</td>'
            f'<td class="{"pos" if t["pnl_1_mes"]>=0 else "neg"}">${t["pnl_1_mes"]:,.2f}</td>'
            f'<td>{t["reason"]}</td></tr>'
            for t in r['trades']
        )
        rows.append(f"""
            <div class="session">
              <h2>{name} — {r['ticker']} <span class="window">({r['window_pst']} PST, force-exit {r['force_exit_pst']})</span></h2>
              <div class="daterange">Data range: <b>{r['date_range']}</b></div>
              <table class="stats">
                <tr><th>Trades</th><td>{s['n']}</td>
                    <th>Win rate</th><td class="{'pos' if s['win_rate']>=50 else 'neg'}">{s['win_rate']}%</td>
                    <th>Total return</th><td class="{'pos' if s['total_ret_pct']>=0 else 'neg'}">{s['total_ret_pct']}%</td></tr>
                <tr><th>Avg win</th><td class="pos">{s['avg_win']}%</td>
                    <th>Avg loss</th><td class="neg">{s['avg_loss']}%</td>
                    <th>Best / Worst</th><td>{s['best']}% / {s['worst']}%</td></tr>
                <tr><th>ES points</th><td>{s['total_es_points']}</td>
                    <th>Forced exits</th><td colspan="3">{s['forced']} (session end)</td></tr>
              </table>
              <table class="stats pnl">
                <tr><th colspan="4">Dollar P&amp;L by contract size{' (SPY→ES ≈ 10×)' if r['ticker']=='SPY' else ''}</th></tr>
                <tr><th>1 MES</th><td class="{'pos' if s['pnl_usd']['1_MES']>=0 else 'neg'}">${s['pnl_usd']['1_MES']:,.2f}</td>
                    <th>3 MES</th><td class="{'pos' if s['pnl_usd']['3_MES']>=0 else 'neg'}">${s['pnl_usd']['3_MES']:,.2f}</td></tr>
                <tr><th>5 MES</th><td class="{'pos' if s['pnl_usd']['5_MES']>=0 else 'neg'}">${s['pnl_usd']['5_MES']:,.2f}</td>
                    <th>1 ES</th><td class="{'pos' if s['pnl_usd']['1_ES']>=0 else 'neg'}">${s['pnl_usd']['1_ES']:,.2f}</td></tr>
              </table>
              <div class="chart" id="chart_{name}"></div>
              <div class="legend">
                <span class="vwap-swatch">— VWAP</span> &nbsp;·&nbsp;
                <span class="arrow up">▲</span> buy (close &gt; VWAP cross) &nbsp;·&nbsp;
                <span class="arrow down">▼</span> sell (close &lt; VWAP cross; red = loss)
              </div>
              <details><summary>Show {len(r['trades'])} trades</summary>
                <table class="trades">
                  <tr><th>Entry</th><th>Exit</th><th>Entry $</th><th>Exit $</th><th>Return</th><th>1 MES $</th><th>Reason</th></tr>
                  {trade_rows}
                </table>
              </details>
            </div>
        """)

    payload_json = json.dumps(chart_payload)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>VWAP Session Backtest</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px; margin: 30px auto; padding: 0 20px; color: #222; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 30px; }}
  .session {{ border: 1px solid #ddd; border-radius: 8px; padding: 16px 20px; margin-bottom: 24px; }}
  .session h2 {{ font-size: 17px; margin-top: 0; margin-bottom: 4px; }}
  .session h2 .window {{ color: #666; font-weight: 400; font-size: 14px; }}
  .daterange {{ color: #555; font-size: 13px; margin-bottom: 12px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  table.stats td, table.stats th {{ padding: 6px 10px; text-align: left; border-bottom: 1px solid #eee; }}
  table.stats th {{ background: #f7f7f9; font-weight: 600; width: 12%; }}
  table.stats.pnl {{ margin-top: 8px; }}
  table.stats.pnl th {{ background: #eef6ff; }}
  table.trades {{ margin-top: 10px; }}
  table.trades th, table.trades td {{ padding: 4px 8px; border-bottom: 1px solid #f0f0f0; font-family: ui-monospace, monospace; font-size: 12px; }}
  .pos {{ color: #1a7f37; }}
  .neg {{ color: #c23030; }}
  details summary {{ cursor: pointer; margin-top: 10px; color: #555; font-size: 13px; }}
  .chart {{ height: 380px; margin-top: 12px; border: 1px solid #eee; border-radius: 4px; }}
  .legend {{ font-size: 12px; color: #666; margin-top: 6px; }}
  .legend .arrow.up {{ color: #1a7f37; font-weight: bold; }}
  .legend .arrow.down {{ color: #c23030; font-weight: bold; }}
  .vwap-swatch {{ color: #e67e22; }}
</style></head>
<body>
<h1>VWAP Trend-Follow — 5-Minute Bars{TITLE_SUFFIX}</h1>
<div class="meta">
  Full data range: {meta['data_start'][:16]} → {meta['data_end'][:16]} PST · {meta['bars']:,} total bars · Long-only ·
  Buy on close crossing above VWAP, sell on cross below · Per-session VWAP reset each calendar day · Force-exit 10 min after session end · Times on charts are <b>PST wall-clock</b>.
</div>
{''.join(rows)}
<script>
  const DATA = {payload_json};
  for (const [name, d] of Object.entries(DATA)) {{
    const el = document.getElementById('chart_' + name);
    if (!el || !d.bars.length) continue;
    const chart = LightweightCharts.createChart(el, {{
      layout: {{ background: {{ color: '#fff' }}, textColor: '#222' }},
      grid: {{ vertLines: {{ color: '#f3f3f3' }}, horzLines: {{ color: '#f3f3f3' }} }},
      timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: '#ddd' }},
      rightPriceScale: {{ borderColor: '#ddd' }},
      crosshair: {{ mode: 1 }}, autoSize: true,
    }});
    const candles = chart.addCandlestickSeries({{
      upColor: '#1a7f37', downColor: '#c23030',
      borderUpColor: '#1a7f37', borderDownColor: '#c23030',
      wickUpColor: '#1a7f37', wickDownColor: '#c23030',
    }});
    candles.setData(d.bars);
    const vwapLine = chart.addLineSeries({{ color: '#e67e22', lineWidth: 2, priceLineVisible: false, lastValueVisible: false }});
    vwapLine.setData(d.vwap);
    if (d.markers.length) candles.setMarkers(d.markers);
    chart.timeScale().fitContent();
  }}
</script>
</body></html>"""
    with open(OUT_HTML, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT_HTML}")


if __name__ == "__main__":
    run()
