"""Overlay all 4 RSI exit targets on the same trades — see where each fires.

Runs the relaxed RSI+VWAP strategy with exit=90 (which keeps positions open the
longest). For each resulting trade, replays what would have happened with exit
at 60/70/80 as well — or if the VWAP stop would have fired first.

Picks the top 5 trades by the best variant's P&L (RSI>80) and shows each as a
price chart (candles + VWAP + 4 colored exit arrows) plus an RSI panel with
horizontal lines at 30/60/70/80/90 so you can literally see where each exit
would have triggered.
"""
import contextlib
import io
import json
import os

import pandas as pd

import rsi_vwap_relaxed_session_backtest as m

EXIT_LEVELS = [60, 70, 80, 90]
EXIT_COLORS = {60: "#60a5fa", 70: "#4ade80", 80: "#fbbf24", 90: "#f87171"}
SESSIONS_CFG = m.SESSIONS
OUT_HTML = os.path.join(m.EXPORTS, "rsi_vwap_best_trades_comparison.html")
TOP_N = 5


def wall_seconds(ts: pd.Timestamp) -> int:
    return int(ts.timestamp()) + int(ts.utcoffset().total_seconds())


def run_variant_and_get_data(exit_level: int):
    """Run strategy with given exit level, return {sess: {trades, rsi, vwap, df, cfg}}."""
    m.EXIT_LEVEL = exit_level
    m.OUT_HTML = os.path.join(m.EXPORTS, f"__tmp_{exit_level}.html")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = m.run()
    try:
        os.remove(m.OUT_HTML)
    except OSError:
        pass
    # We also need the underlying rsi/vwap series for replay
    out = {}
    data_by_ticker = {}
    for sess, cfg in SESSIONS_CFG.items():
        tk = cfg["ticker"]
        if tk not in data_by_ticker:
            data_by_ticker[tk] = m.load_5m(tk)
        df = data_by_ticker[tk]
        rsi = m.compute_rsi(df["Close"])
        vwap = m.compute_session_vwap(df, cfg)
        out[sess] = {"trades": r[sess]["trades"], "df": df, "rsi": rsi, "vwap": vwap, "cfg": cfg}
    return out


def replay_alt_exits(trade: dict, df: pd.DataFrame, rsi: pd.Series, vwap: pd.Series, cfg: dict) -> dict:
    """For a trade that exited at exit_time, compute what exit would have happened
    at each alternative RSI level (60/70/80/90).

    Returns {level: {exit_time, exit_px, reason, ret_pct, pnl_1_mes, pnl_1_es, es_points}}
    """
    entry_ts = pd.Timestamp(trade["entry_time"])
    entry_px = trade["entry"]
    must_close_by = m.force_close_by(entry_ts, cfg)
    ticker = cfg["ticker"]

    # Bars strictly after entry_ts in the same session day (no gap)
    # We step through in the same order as the simulator.
    close = df["Close"]
    # Slice from entry_ts exclusive through force-close bar inclusive
    post = df.loc[df.index > entry_ts]
    if post.empty:
        return {}

    # Precompute prev-bar RSI for cross checks
    prev_rsi = rsi.shift(1)

    result = {}
    for level in EXIT_LEVELS:
        cross = (rsi > level) & (prev_rsi <= level)
        exit_ts = None
        exit_px = None
        reason = None
        for ts, px in post["Close"].items():
            if pd.isna(px):
                continue
            # Force-exit reached (regardless of in-window)
            if ts >= must_close_by:
                exit_ts = ts
                exit_px = float(px)
                reason = "force_exit"
                break
            # Only evaluate signals within the session window
            if not m.in_session(ts, cfg["start"], cfg["end"]):
                continue
            # VWAP stop fires on close < vwap
            vw = vwap.loc[ts]
            if pd.notna(vw) and float(px) < float(vw):
                exit_ts = ts
                exit_px = float(px)
                reason = "below_vwap_stop"
                break
            # Target cross
            if ts in cross.index and bool(cross.loc[ts]):
                exit_ts = ts
                exit_px = float(px)
                reason = f"rsi_cross_{level}"
                break
        if exit_ts is None:
            # No signal found by end of data — use last bar
            exit_ts = close.index[-1]
            exit_px = float(close.iloc[-1])
            reason = "eod_data"
        pts = (exit_px - entry_px) * (m.SPY_TO_ES if ticker == "SPY" else 1)
        ret_pct = (exit_px / entry_px - 1) * 100
        result[level] = {
            "exit_time": exit_ts.isoformat(),
            "exit_px": exit_px,
            "reason": reason,
            "ret_pct": round(ret_pct, 3),
            "es_points": round(pts, 3),
            "pnl_1_mes": round(pts * 5, 2),
            "pnl_1_es": round(pts * 50, 2),
        }
    return result


def session_bars_window(df, start_ts, end_ts, cfg, pad_bars=20):
    """Return OHLC list covering pad_bars before start_ts through pad_bars after end_ts,
    restricted to in-session bars only (so the chart doesn't have weird gaps)."""
    mask = df.index.map(lambda ts: m.in_session(ts, cfg["start"], cfg["end"]))
    sub = df[mask]
    idx = sub.index
    # Find positions
    before = idx.searchsorted(start_ts, side="left")
    after = idx.searchsorted(end_ts, side="right")
    lo = max(0, before - pad_bars)
    hi = min(len(idx), after + pad_bars)
    window_df = sub.iloc[lo:hi]
    out, seen = [], set()
    for ts, row in window_df.iterrows():
        t = wall_seconds(ts)
        if t in seen:
            continue
        seen.add(t)
        out.append({
            "time": t,
            "open": float(row["Open"]), "high": float(row["High"]),
            "low": float(row["Low"]), "close": float(row["Close"]),
        })
    return out, window_df.index


def series_for_window(series: pd.Series, window_index) -> list:
    out, seen = [], set()
    for ts in window_index:
        v = series.loc[ts] if ts in series.index else None
        if v is None or pd.isna(v):
            continue
        t = wall_seconds(ts)
        if t in seen:
            continue
        seen.add(t)
        out.append({"time": t, "value": float(v)})
    return out


def build():
    # Run once with exit=90 to get the longest-held trades as the superset
    base = run_variant_and_get_data(90)

    # For each trade, compute alt exits and pick "score" as PnL at level 80 (best variant)
    enriched = []
    for sess, d in base.items():
        cfg = d["cfg"]
        for t in d["trades"]:
            alts = replay_alt_exits(t, d["df"], d["rsi"], d["vwap"], cfg)
            if not alts:
                continue
            score = alts[80]["pnl_1_mes"]
            enriched.append({
                "sess": sess, "cfg": cfg,
                "trade": t, "alts": alts, "score": score,
                "df": d["df"], "rsi": d["rsi"], "vwap": d["vwap"],
            })

    # Keep top N by score
    enriched.sort(key=lambda x: x["score"], reverse=True)
    top = enriched[:TOP_N]

    # Build payload for JS rendering
    cards = []
    chart_payload = {}
    for i, e in enumerate(top):
        t = e["trade"]
        alts = e["alts"]
        cfg = e["cfg"]
        df = e["df"]
        rsi = e["rsi"]
        vwap = e["vwap"]

        entry_ts = pd.Timestamp(t["entry_time"])
        # Latest alt exit (for determining chart window)
        latest_exit_ts = max(pd.Timestamp(alts[lvl]["exit_time"]) for lvl in EXIT_LEVELS)

        bars, window_idx = session_bars_window(df, entry_ts, latest_exit_ts, cfg, pad_bars=15)
        vwap_line = series_for_window(vwap, window_idx)
        rsi_line = series_for_window(rsi, window_idx)

        # Markers: entry + 4 exits
        markers = [{
            "time": wall_seconds(entry_ts),
            "position": "belowBar",
            "color": "#1a7f37",
            "shape": "arrowUp",
            "text": f"ENTRY {t['entry']:.2f} (RSI {t['entry_rsi']})",
        }]
        for lvl in EXIT_LEVELS:
            a = alts[lvl]
            et = pd.Timestamp(a["exit_time"])
            reason_short = {"rsi_cross_60": "R60", "rsi_cross_70": "R70", "rsi_cross_80": "R80",
                           "rsi_cross_90": "R90", "below_vwap_stop": "VWAP", "force_exit": "FORCE"}.get(a["reason"], a["reason"])
            markers.append({
                "time": wall_seconds(et),
                "position": "aboveBar",
                "color": EXIT_COLORS[lvl],
                "shape": "circle",
                "text": f">{lvl}: {reason_short} ${a['pnl_1_mes']:,.0f}",
            })
        markers.sort(key=lambda mk: mk["time"])

        chart_payload[i] = {
            "bars": bars, "vwap": vwap_line, "rsi": rsi_line, "markers": markers,
        }

        # Build the stat table per trade
        rows_html = ""
        for lvl in EXIT_LEVELS:
            a = alts[lvl]
            cls_mes = "pos" if a["pnl_1_mes"] >= 0 else "neg"
            cls_es = "pos" if a["pnl_1_es"] >= 0 else "neg"
            reason_label = {
                "rsi_cross_60": f"RSI target hit at {lvl}",
                "rsi_cross_70": f"RSI target hit at {lvl}",
                "rsi_cross_80": f"RSI target hit at {lvl}",
                "rsi_cross_90": f"RSI target hit at {lvl}",
                "below_vwap_stop": "stopped out below VWAP",
                "force_exit": "force-exit at session end",
                "eod_data": "end of data",
            }.get(a["reason"], a["reason"])
            dot = f'<span class="dot" style="background:{EXIT_COLORS[lvl]}"></span>'
            rows_html += (f'<tr><td>{dot} <b>RSI&gt;{lvl}</b></td>'
                          f'<td class="num">{a["exit_time"][11:16]}</td>'
                          f'<td class="num">{a["exit_px"]:.2f}</td>'
                          f'<td class="num {cls_mes}">{a["ret_pct"]:+.3f}%</td>'
                          f'<td class="num {cls_mes}">${a["pnl_1_mes"]:,.2f}</td>'
                          f'<td class="num {cls_es}">${a["pnl_1_es"]:,.2f}</td>'
                          f'<td class="muted">{reason_label}</td></tr>')

        sess_label = {"day": "Day (SPY)", "evening": "Evening (ES)", "overnight": "Overnight (ES)"}[e["sess"]]

        cards.append(f"""
          <div class="trade-card">
            <div class="card-head">
              <div>
                <span class="rank">#{i+1}</span>
                <span class="entry-label">{t['entry_time'][:16]} · {sess_label}</span>
              </div>
              <div class="entry-detail">
                Entry <b>{t['entry']:.2f}</b> (RSI {t['entry_rsi']})
              </div>
            </div>
            <table class="alt-table">
              <thead><tr><th>Exit rule</th><th>Time</th><th>Px</th><th>Return</th><th>1 MES</th><th>1 ES</th><th>Reason</th></tr></thead>
              <tbody>{rows_html}</tbody>
            </table>
            <div class="chart" id="price_{i}"></div>
            <div class="chart rsi" id="rsi_{i}"></div>
          </div>
        """)

    # Build final HTML
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>RSI Exit Comparison — Best Trades</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px; margin: 30px auto; padding: 0 20px; color: #222; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; letter-spacing: -0.01em; }}
  .sub {{ color: #666; font-weight: 400; font-size: 15px; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 28px; }}
  .legend-row {{ display: flex; gap: 16px; background: #f7f7f9; padding: 10px 14px; border-radius: 8px;
                 font-size: 13px; margin-bottom: 24px; }}
  .legend-row span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; }}
  .trade-card {{ border: 1px solid #ddd; border-radius: 10px; padding: 18px 22px; margin-bottom: 22px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }}
  .rank {{ background: #eef6ff; color: #1a52a0; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; margin-right: 10px; }}
  .entry-label {{ font-size: 15px; font-weight: 600; }}
  .entry-detail {{ color: #666; font-size: 13px; font-family: ui-monospace, monospace; }}
  table.alt-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 10px; }}
  table.alt-table th, table.alt-table td {{ padding: 5px 10px; border-bottom: 1px solid #f0f0f0; text-align: left; }}
  table.alt-table th {{ background: #fafafa; font-weight: 600; color: #555; }}
  .num {{ font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; text-align: right; }}
  .pos {{ color: #1a7f37; }}
  .neg {{ color: #c23030; }}
  .muted {{ color: #888; font-size: 11px; }}
  .chart {{ height: 320px; border: 1px solid #eee; border-radius: 4px; margin-top: 8px; }}
  .chart.rsi {{ height: 140px; margin-top: 4px; }}
</style></head>
<body>
<h1>Best Trades — RSI Exit Target Comparison <span class="sub">(top {TOP_N} by RSI&gt;80 P&L)</span></h1>
<div class="meta">
  Each trade below shares the same <b>entry</b> (RSI recovered above 40 after a dip, close&gt;VWAP). Only the
  <b>exit rule</b> differs. Each card shows where RSI&gt;60, 70, 80, 90 would have fired — or whether the VWAP stop
  fired first. Dashed lines in the RSI panel mark each threshold.
</div>
<div class="legend-row">
  <span><span class="dot" style="background:#60a5fa"></span>exit at RSI&gt;60</span>
  <span><span class="dot" style="background:#4ade80"></span>exit at RSI&gt;70</span>
  <span><span class="dot" style="background:#fbbf24"></span>exit at RSI&gt;80</span>
  <span><span class="dot" style="background:#f87171"></span>exit at RSI&gt;90</span>
  <span style="margin-left: auto; color: #888;">orange line = VWAP · purple = RSI</span>
</div>
{''.join(cards)}

<script>
  const DATA = {json.dumps(chart_payload)};
  const LEVELS = {json.dumps(EXIT_LEVELS)};
  const LEVEL_COLORS = {json.dumps({str(k): v for k, v in EXIT_COLORS.items()})};

  for (const [i, d] of Object.entries(DATA)) {{
    const priceEl = document.getElementById('price_' + i);
    const rsiEl = document.getElementById('rsi_' + i);
    if (!priceEl || !d.bars.length) continue;

    const priceChart = LightweightCharts.createChart(priceEl, {{
      layout: {{ background: {{ color: '#fff' }}, textColor: '#222' }},
      grid: {{ vertLines: {{ color: '#f3f3f3' }}, horzLines: {{ color: '#f3f3f3' }} }},
      timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: '#ddd' }},
      rightPriceScale: {{ borderColor: '#ddd' }},
      crosshair: {{ mode: 1 }}, autoSize: true,
    }});
    const candles = priceChart.addCandlestickSeries({{
      upColor: '#1a7f37', downColor: '#c23030',
      borderUpColor: '#1a7f37', borderDownColor: '#c23030',
      wickUpColor: '#1a7f37', wickDownColor: '#c23030',
    }});
    candles.setData(d.bars);
    const vwap = priceChart.addLineSeries({{ color: '#e67e22', lineWidth: 2, priceLineVisible: false, lastValueVisible: false }});
    vwap.setData(d.vwap);
    if (d.markers.length) candles.setMarkers(d.markers);
    priceChart.timeScale().fitContent();

    const rsiChart = LightweightCharts.createChart(rsiEl, {{
      layout: {{ background: {{ color: '#fafafa' }}, textColor: '#666' }},
      grid: {{ vertLines: {{ color: '#f0f0f0' }}, horzLines: {{ color: '#f0f0f0' }} }},
      timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: '#ddd' }},
      rightPriceScale: {{ borderColor: '#ddd' }}, autoSize: true,
    }});
    const rsi = rsiChart.addLineSeries({{ color: '#7b1fa2', lineWidth: 2, priceLineVisible: false }});
    rsi.setData(d.rsi);
    // Horizontal threshold lines at 30, 60, 70, 80, 90
    const levels = [[30, '#1a7f37', 2], [60, '#60a5fa', 0], [70, '#4ade80', 0], [80, '#fbbf24', 0], [90, '#f87171', 0]];
    for (const [val, col, style] of levels) {{
      const s = rsiChart.addLineSeries({{ color: col, lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false }});
      s.setData(d.rsi.map(p => ({{time: p.time, value: val}})));
    }}
    rsiChart.timeScale().fitContent();

    // Sync
    priceChart.timeScale().subscribeVisibleLogicalRangeChange(r => r && rsiChart.timeScale().setVisibleLogicalRange(r));
    rsiChart.timeScale().subscribeVisibleLogicalRangeChange(r => r && priceChart.timeScale().setVisibleLogicalRange(r));
  }}
</script>
</body></html>"""

    with open(OUT_HTML, "w") as f:
        f.write(html)
    print(f"Wrote {OUT_HTML}")


if __name__ == "__main__":
    build()
