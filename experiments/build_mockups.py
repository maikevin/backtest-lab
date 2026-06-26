"""Build 5 presentation-ready mockups from the backtest strategies.

Outputs to backtest-lab/exports/mockups/:
  index.html          — landing / navigation
  1_equity.html       — equity curves (cumulative $ P&L over time)
  2_dashboard.html    — leaderboard dashboard with KPIs
  3_dark.html         — dark "quant desk" themed deep-dive
  4_distribution.html — return-distribution histograms
  5_hero.html         — annotated hero-trade zoom

Runs each strategy module once (cached after first yfinance fetch), then
generates all 5 HTMLs. Each file is self-contained with embedded data.
"""
import contextlib
import io
import json
import os

import pandas as pd

import macd_session_backtest as macd_mod
import bbands_session_backtest as bb_long_mod
import bbands_short_session_backtest as bb_short_mod
import bbands_bidir_session_backtest as bb_bidir_mod

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "exports", "mockups")
os.makedirs(OUT, exist_ok=True)

STRATEGIES = [
    ("MACD",      "MACD 12/26/9 crossover (long)",            macd_mod,     "#60a5fa"),
    ("BB_Long",   "Bollinger 20/2σ mean-rev (long)",          bb_long_mod,  "#4ade80"),
    ("BB_Short",  "Bollinger 20/2σ mean-rev (short)",         bb_short_mod, "#f87171"),
    ("BB_Bidir",  "Bollinger 20/2σ mean-rev (both)",          bb_bidir_mod, "#fbbf24"),
]

SESSION_ORDER = ["day", "evening", "overnight"]
SESSION_LABELS = {
    "day": "Day · 06:00–13:00 PST",
    "evening": "Evening · 15:00–24:00 PST",
    "overnight": "Overnight · 00:00–06:00 PST",
}


def gather():
    data = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for key, label, mod, color in STRATEGIES:
            print(f"Running {key}...")
            data[key] = mod.run()
    return data


def equity_curve(trades):
    """Return list of {time: unix_sec_pst_wall, cum: $} built from trades' 1MES P&L."""
    items = sorted(trades, key=lambda t: t["exit_time"])
    pts = []
    cum = 0.0
    for t in items:
        cum += t["pnl_1_mes"]
        ts = pd.Timestamp(t["exit_time"])
        wall = int(ts.timestamp()) + int(ts.utcoffset().total_seconds())
        pts.append({"t": wall, "v": round(cum, 2)})
    return pts


# ----------------------------------------------------------------------
# Shared CSS used across mockups
# ----------------------------------------------------------------------
BASE_CSS = """
  *, *::before, *::after { box-sizing: border-box; }
  body { margin: 0; padding: 0; background: #0b0f14; color: #e8eaed;
    font-family: -apple-system, 'Inter', system-ui, sans-serif; }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 40px 32px 80px; }
  h1 { font-size: 42px; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 6px; }
  h1 .sub { color: #7a8699; font-weight: 400; font-size: 20px; letter-spacing: 0; }
  h2 { font-size: 22px; font-weight: 600; margin: 40px 0 16px; letter-spacing: -0.01em; }
  .meta { color: #7a8699; font-size: 13px; margin-bottom: 30px; }
  .nav { display: flex; gap: 16px; margin-bottom: 40px; flex-wrap: wrap; }
  .nav a { color: #60a5fa; text-decoration: none; font-size: 13px; padding: 6px 12px;
    border: 1px solid #1f2937; border-radius: 6px; }
  .nav a:hover { background: #141a22; }
  .num { font-family: ui-monospace, 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }
  .pos { color: #4ade80; }
  .neg { color: #f87171; }
  .muted { color: #7a8699; }
  .card { background: #141a22; border: 1px solid #1f2937; border-radius: 10px; padding: 20px 22px; }
"""

NAV_HTML = """
<div class="nav">
  <a href="index.html">← Index</a>
  <a href="1_equity.html">1. Equity Curves</a>
  <a href="2_dashboard.html">2. Dashboard</a>
  <a href="3_dark.html">3. Dark Theme</a>
  <a href="4_distribution.html">4. Distribution</a>
  <a href="5_hero.html">5. Hero Trade</a>
</div>
"""


# ======================================================================
# Mockup 1: Equity Curves
# ======================================================================
def build_equity(all_data):
    # Per session, per strategy: equity curve
    sessions_payload = {}
    for sess in SESSION_ORDER:
        series = []
        for key, label, _, color in STRATEGIES:
            trades = all_data[key][sess]["trades"]
            pts = equity_curve(trades)
            series.append({"key": key, "label": label, "color": color, "points": pts,
                           "final": pts[-1]["v"] if pts else 0})
        sessions_payload[sess] = series

    # Best combo (over all sessions)
    best = {"key": "", "sess": "", "final": -1e18}
    for sess, series in sessions_payload.items():
        for s in series:
            if s["final"] > best["final"]:
                best = {"key": s["key"], "label": s["label"], "sess": sess, "final": s["final"],
                        "color": s["color"]}

    payload_json = json.dumps(sessions_payload)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Equity Curves — Backtest Mockup 1</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>{BASE_CSS}
  .hero {{ padding: 28px 32px; background: linear-gradient(135deg, #141a22, #0f1419);
    border: 1px solid #1f2937; border-radius: 14px; margin: 20px 0 40px; }}
  .hero .lbl {{ color: #7a8699; font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; }}
  .hero .big {{ font-size: 56px; font-weight: 700; margin: 4px 0; letter-spacing: -0.03em; }}
  .hero .sub {{ color: #a3adbf; font-size: 15px; }}
  .chart-card {{ background: #141a22; border: 1px solid #1f2937; border-radius: 10px;
    padding: 16px 20px 6px; margin-bottom: 22px; }}
  .chart-card h3 {{ margin: 0 0 4px; font-size: 17px; font-weight: 600; }}
  .chart-card .desc {{ color: #7a8699; font-size: 12px; margin-bottom: 12px; }}
  .chart-card canvas {{ height: 280px !important; width: 100% !important; }}
  .final-row {{ display: flex; gap: 14px; flex-wrap: wrap; margin-top: 8px; padding-top: 12px;
    border-top: 1px solid #1f2937; font-size: 12px; }}
  .pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
    border-radius: 999px; background: #0b0f14; }}
  .pill .dot {{ width: 8px; height: 8px; border-radius: 50%; }}
</style></head>
<body>
<div class="wrap">
  {NAV_HTML}
  <h1>Equity Curves <span class="sub">Cumulative $ P&L, trading 1 MES</span></h1>
  <div class="meta">Gross returns, ~60 days of 5-min bars. Each line = one strategy's running $ P&L if trading a single MES contract.</div>

  <div class="hero">
    <div class="lbl">Best strategy × session</div>
    <div class="big num" style="color: {best['color']}">+${best['final']:,.0f}</div>
    <div class="sub">{best['label']} · {SESSION_LABELS[best['sess']]}</div>
  </div>

  <div id="charts"></div>
</div>

<script>
  const DATA = {payload_json};
  const LABELS = {json.dumps(SESSION_LABELS)};
  const host = document.getElementById('charts');

  for (const sess of Object.keys(DATA)) {{
    const card = document.createElement('div');
    card.className = 'chart-card';
    const title = document.createElement('h3');
    title.textContent = LABELS[sess];
    const desc = document.createElement('div');
    desc.className = 'desc';
    desc.textContent = 'Running $ P&L over time — 1 MES contract';
    const canvas = document.createElement('canvas');
    card.appendChild(title); card.appendChild(desc); card.appendChild(canvas);

    const finals = document.createElement('div');
    finals.className = 'final-row';
    for (const s of DATA[sess]) {{
      const pill = document.createElement('span');
      pill.className = 'pill';
      const cls = s.final >= 0 ? 'pos' : 'neg';
      pill.innerHTML = '<span class="dot" style="background:'+s.color+'"></span>' +
                       '<span>'+s.key+'</span>' +
                       '<span class="num '+cls+'">'+(s.final>=0?'+':'')+'$'+s.final.toLocaleString()+'</span>';
      finals.appendChild(pill);
    }}
    card.appendChild(finals);
    host.appendChild(card);

    new Chart(canvas.getContext('2d'), {{
      type: 'line',
      data: {{
        datasets: DATA[sess].map(s => ({{
          label: s.key,
          data: s.points.map(p => ({{x: p.t * 1000, y: p.v}})),
          borderColor: s.color,
          backgroundColor: s.color + '22',
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.1,
          stepped: false,
        }})),
      }},
      options: {{
        responsive: true, maintainAspectRatio: false,
        interaction: {{ mode: 'index', intersect: false }},
        scales: {{
          x: {{ type: 'time', time: {{ unit: 'day' }}, grid: {{ color: '#1f2937' }}, ticks: {{ color: '#7a8699' }} }},
          y: {{ grid: {{ color: '#1f2937' }}, ticks: {{ color: '#7a8699', callback: v => '$' + v.toLocaleString() }} }},
        }},
        plugins: {{
          legend: {{ labels: {{ color: '#e8eaed', font: {{ size: 12 }} }} }},
          tooltip: {{ backgroundColor: '#0b0f14', borderColor: '#1f2937', borderWidth: 1,
            callbacks: {{ label: ctx => ctx.dataset.label + ': $' + ctx.parsed.y.toLocaleString() }} }},
        }},
      }}
    }});
  }}
</script>
</body></html>"""
    write(html, "1_equity.html")


# ======================================================================
# Mockup 2: Dashboard
# ======================================================================
def build_dashboard(all_data):
    # Leaderboard: strategy × session cells with {pnl_1mes, pnl_1es, win_rate, n_trades, ret_pct}
    grid = []
    kpi_best = {"val": -1e18}
    kpi_worst = {"val": 1e18}
    kpi_total_trades = 0
    kpi_best_trade = {"val": -1e18}

    for key, label, _, color in STRATEGIES:
        row = {"key": key, "label": label, "color": color, "cells": []}
        for sess in SESSION_ORDER:
            r = all_data[key][sess]
            s = r["stats"]
            cell = {
                "sess": sess,
                "pnl_1mes": s["pnl_usd"]["1_MES"],
                "pnl_1es":  s["pnl_usd"]["1_ES"],
                "win_rate": s["win_rate"],
                "n": s["n"],
                "ret_pct": s["total_ret_pct"],
            }
            row["cells"].append(cell)
            kpi_total_trades += s["n"]
            if cell["pnl_1mes"] > kpi_best["val"]:
                kpi_best = {"val": cell["pnl_1mes"], "strategy": key, "sess": sess}
            if cell["pnl_1mes"] < kpi_worst["val"]:
                kpi_worst = {"val": cell["pnl_1mes"], "strategy": key, "sess": sess}
            for t in r["trades"]:
                if t["pnl_1_mes"] > kpi_best_trade["val"]:
                    kpi_best_trade = {
                        "val": t["pnl_1_mes"], "entry": t["entry"], "exit": t["exit"],
                        "strategy": key, "sess": sess, "time": t["exit_time"][:16],
                    }

    # Color helper (JS)
    cells_html = []
    for row in grid:
        pass  # handled in template below

    # Produce HTML
    def fmt_cell(cell):
        pnl = cell["pnl_1mes"]
        cls = "pos" if pnl >= 0 else "neg"
        sign = "+" if pnl >= 0 else ""
        return f"""
          <div class="cell">
            <div class="sess-lbl">{SESSION_LABELS[cell['sess']].split('·')[0].strip()}</div>
            <div class="num big-val {cls}">{sign}${cell['pnl_1mes']:,.0f}</div>
            <div class="num detail muted">1 ES: {sign}${cell['pnl_1es']:,.0f}</div>
            <div class="mini">
              <span class="num muted">{cell['n']} trades</span>
              <span class="num {'pos' if cell['win_rate']>=50 else 'neg'}">{cell['win_rate']}% win</span>
            </div>
          </div>
        """

    rows_html = ""
    for key, label, _, color in STRATEGIES:
        r = all_data[key]
        row_cells = ""
        for sess in SESSION_ORDER:
            s = r[sess]["stats"]
            cell = {"sess": sess, "pnl_1mes": s["pnl_usd"]["1_MES"],
                    "pnl_1es": s["pnl_usd"]["1_ES"], "win_rate": s["win_rate"], "n": s["n"]}
            row_cells += fmt_cell(cell)
        rows_html += f"""
          <div class="strat-row">
            <div class="strat-head" style="border-left: 4px solid {color}">
              <div class="strat-name">{key}</div>
              <div class="strat-sub muted">{label}</div>
            </div>
            <div class="cells">{row_cells}</div>
          </div>
        """

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Backtest Dashboard</title>
<style>{BASE_CSS}
  .kpi-row {{ display: grid; grid-template-columns: 2fr 1fr 1fr 1fr; gap: 14px; margin: 30px 0 40px; }}
  .kpi {{ background: #141a22; border: 1px solid #1f2937; border-radius: 12px; padding: 20px 22px; }}
  .kpi.hero {{ background: linear-gradient(135deg, #0d2818, #0b0f14); border-color: #1a4d30; }}
  .kpi .lbl {{ color: #7a8699; font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px; }}
  .kpi .v {{ font-size: 36px; font-weight: 700; letter-spacing: -0.02em; }}
  .kpi.hero .v {{ font-size: 56px; color: #4ade80; }}
  .kpi .sub {{ color: #a3adbf; font-size: 13px; margin-top: 4px; }}
  .strat-row {{ display: grid; grid-template-columns: 260px 1fr; gap: 18px; margin-bottom: 14px;
    background: #141a22; border: 1px solid #1f2937; border-radius: 12px; overflow: hidden; }}
  .strat-head {{ padding: 20px 22px; padding-left: 18px; display: flex; flex-direction: column; justify-content: center; }}
  .strat-name {{ font-weight: 600; font-size: 15px; margin-bottom: 3px; }}
  .strat-sub {{ font-size: 12px; }}
  .cells {{ display: grid; grid-template-columns: repeat(3, 1fr); border-left: 1px solid #1f2937; }}
  .cell {{ padding: 16px 20px; border-right: 1px solid #1f2937; }}
  .cell:last-child {{ border-right: 0; }}
  .cell .sess-lbl {{ color: #7a8699; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px; }}
  .cell .big-val {{ font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  .cell .detail {{ font-size: 12px; margin-top: 2px; }}
  .cell .mini {{ display: flex; gap: 10px; font-size: 11px; margin-top: 8px; }}
</style></head>
<body>
<div class="wrap">
  {NAV_HTML}
  <h1>Backtest Scoreboard <span class="sub">4 strategies × 3 sessions · 1 MES</span></h1>
  <div class="meta">~60 days of SPY (day session) and ES=F (evening / overnight) 5-min bars, gross of fees/slippage.</div>

  <div class="kpi-row">
    <div class="kpi hero">
      <div class="lbl">Best Combo</div>
      <div class="v num">+${kpi_best['val']:,.0f}</div>
      <div class="sub">{kpi_best['strategy']} · {SESSION_LABELS[kpi_best['sess']]}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Total Trades</div>
      <div class="v num">{kpi_total_trades:,}</div>
      <div class="sub">across all strategies</div>
    </div>
    <div class="kpi">
      <div class="lbl">Biggest Single Trade</div>
      <div class="v num pos">+${kpi_best_trade['val']:,.0f}</div>
      <div class="sub">{kpi_best_trade['strategy']} · {kpi_best_trade['time']}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Worst Combo</div>
      <div class="v num neg">${kpi_worst['val']:,.0f}</div>
      <div class="sub">{kpi_worst['strategy']} · {SESSION_LABELS[kpi_worst['sess']]}</div>
    </div>
  </div>

  <h2>Leaderboard — $ P&L per Strategy / Session (trading 1 MES)</h2>
  {rows_html}
</div>
</body></html>"""
    write(html, "2_dashboard.html")


# ======================================================================
# Mockup 3: Dark Quant Theme (restyled bidir strategy)
# ======================================================================
def build_dark(all_data):
    # Show BB_Bidir in dark quant style
    r = all_data["BB_Bidir"]

    session_cards = []
    chart_payloads = {}
    for sess in SESSION_ORDER:
        data = r[sess]
        s = data["stats"]
        chart_payloads[sess] = {
            "bars": data["bars"], "upper": data["upper"], "mid": data["mid"],
            "lower": data["lower"], "markers": data["markers"],
        }
        session_cards.append(f"""
          <div class="sess-card">
            <div class="sess-head">
              <div class="sess-title">{SESSION_LABELS[sess]}</div>
              <div class="sess-sub muted">{data['ticker']} · {data['date_range']}</div>
            </div>
            <div class="kpi-grid">
              <div class="k"><div class="lbl">Trades</div><div class="v num">{s['n']}</div>
                <div class="sub muted">L {s['n_long']} / S {s['n_short']}</div></div>
              <div class="k"><div class="lbl">Win Rate</div>
                <div class="v num {'pos' if s['win_rate']>=50 else 'neg'}">{s['win_rate']}%</div>
                <div class="sub muted">L {s['win_rate_long']}% / S {s['win_rate_short']}%</div></div>
              <div class="k"><div class="lbl">1 MES P&L</div>
                <div class="v num {'pos' if s['pnl_usd']['1_MES']>=0 else 'neg'}">${s['pnl_usd']['1_MES']:,.0f}</div>
                <div class="sub muted">1 ES: ${s['pnl_usd']['1_ES']:,.0f}</div></div>
              <div class="k"><div class="lbl">Best / Worst</div>
                <div class="v num">{s['best']}% / {s['worst']}%</div>
                <div class="sub muted">{s['forced']} forced exits</div></div>
            </div>
            <div class="chart" id="dark_chart_{sess}"></div>
          </div>
        """)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Dark Quant Theme</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>{BASE_CSS}
  body {{ background: #060a0f; }}
  .sess-card {{ background: #0d1218; border: 1px solid #1a2230; border-radius: 14px;
    padding: 22px; margin-bottom: 24px; }}
  .sess-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 16px; }}
  .sess-title {{ font-size: 18px; font-weight: 600; letter-spacing: -0.01em; }}
  .sess-sub {{ font-size: 12px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }}
  .k {{ background: #0b0f14; border: 1px solid #1a2230; border-radius: 8px; padding: 14px 16px; }}
  .k .lbl {{ color: #6b7684; font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px; }}
  .k .v {{ font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  .k .sub {{ font-size: 11px; margin-top: 2px; }}
  .chart {{ height: 340px; border: 1px solid #1a2230; border-radius: 8px; overflow: hidden; }}
</style></head>
<body>
<div class="wrap">
  {NAV_HTML}
  <h1>BB Bidirectional <span class="sub">Dark quant-desk theme</span></h1>
  <div class="meta">Bollinger 20/2σ · Long &amp; Short · ~60 days 5-min bars · PST wall-clock</div>
  {''.join(session_cards)}
</div>
<script>
  const DATA = {json.dumps(chart_payloads)};
  for (const [sess, d] of Object.entries(DATA)) {{
    const el = document.getElementById('dark_chart_' + sess);
    if (!el || !d.bars.length) continue;
    const chart = LightweightCharts.createChart(el, {{
      layout: {{ background: {{ color: '#0b0f14' }}, textColor: '#a3adbf' }},
      grid: {{ vertLines: {{ color: '#1a2230' }}, horzLines: {{ color: '#1a2230' }} }},
      timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: '#1a2230' }},
      rightPriceScale: {{ borderColor: '#1a2230' }},
      crosshair: {{ mode: 1 }},
      autoSize: true,
    }});
    const candles = chart.addCandlestickSeries({{
      upColor: '#4ade80', downColor: '#f87171',
      borderUpColor: '#4ade80', borderDownColor: '#f87171',
      wickUpColor: '#4ade80', wickDownColor: '#f87171',
    }});
    candles.setData(d.bars);
    const up = chart.addLineSeries({{ color: '#6b7684', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
    const md = chart.addLineSeries({{ color: '#60a5fa', lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false }});
    const lo = chart.addLineSeries({{ color: '#6b7684', lineWidth: 1, priceLineVisible: false, lastValueVisible: false }});
    up.setData(d.upper); md.setData(d.mid); lo.setData(d.lower);
    if (d.markers.length) candles.setMarkers(d.markers);
    chart.timeScale().fitContent();
  }}
</script>
</body></html>"""
    write(html, "3_dark.html")


# ======================================================================
# Mockup 4: Distribution histograms
# ======================================================================
def build_distribution(all_data):
    # Build 4 (strategy) x 3 (session) histogram grid
    def hist(trades, bins=30):
        if not trades:
            return {"bins": [], "counts": [], "mean": 0, "std": 0, "n": 0}
        rets = [t["ret_pct"] for t in trades]
        lo = min(rets); hi = max(rets)
        if lo == hi:
            hi += 0.001
        step = (hi - lo) / bins
        counts = [0] * bins
        for r in rets:
            idx = min(int((r - lo) / step), bins - 1)
            counts[idx] += 1
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        std = var ** 0.5
        return {"bins": [lo + i * step for i in range(bins)], "counts": counts,
                "step": step, "mean": mean, "std": std, "n": len(rets),
                "min": lo, "max": hi,
                "win_pct": round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1)}

    # Generate SVG histogram per cell
    def svg_hist(h, color):
        if not h["bins"]:
            return '<div class="empty">no trades</div>'
        W, H = 260, 100
        max_count = max(h["counts"]) or 1
        bar_w = W / len(h["counts"])
        bars = []
        for i, c in enumerate(h["counts"]):
            bin_start = h["bins"][i]
            is_win = bin_start > 0
            bar_color = color if is_win else "#374151"
            bh = (c / max_count) * H
            bars.append(f'<rect x="{i*bar_w:.2f}" y="{H-bh:.2f}" width="{bar_w-0.5:.2f}" height="{bh:.2f}" fill="{bar_color}" />')
        # Zero line
        zero_x = None
        for i in range(len(h["bins"])):
            if h["bins"][i] <= 0 < h["bins"][i] + h["step"]:
                zero_x = (i + (0 - h["bins"][i]) / h["step"]) * bar_w
                break
        zero_line = f'<line x1="{zero_x:.2f}" y1="0" x2="{zero_x:.2f}" y2="{H}" stroke="#7a8699" stroke-dasharray="2 2" stroke-width="1" />' if zero_x is not None else ''
        return f'''<svg viewBox="0 0 {W} {H}" width="100%" height="{H}" preserveAspectRatio="none">
          {''.join(bars)}
          {zero_line}
        </svg>'''

    rows = ""
    for key, label, _, color in STRATEGIES:
        cells = ""
        for sess in SESSION_ORDER:
            trades = all_data[key][sess]["trades"]
            h = hist(trades)
            if not h["n"]:
                cells += '<div class="cell empty-cell"><div class="empty muted">no trades</div></div>'
                continue
            cls = "pos" if h["mean"] >= 0 else "neg"
            cells += f"""
              <div class="cell">
                <div class="sess-lbl">{SESSION_LABELS[sess].split('·')[0].strip()}</div>
                {svg_hist(h, color)}
                <div class="stats">
                  <span class="muted">n={h['n']}</span>
                  <span class="muted">μ=<span class="{cls}">{h['mean']:+.3f}%</span></span>
                  <span class="muted">σ={h['std']:.3f}%</span>
                  <span class="muted">win <span class="{'pos' if h['win_pct']>=50 else 'neg'}">{h['win_pct']}%</span></span>
                </div>
                <div class="range muted num">{h['min']:+.2f}% → {h['max']:+.2f}%</div>
              </div>
            """
        rows += f"""
          <div class="strat-row">
            <div class="strat-head" style="border-left: 4px solid {color}">
              <div class="strat-name">{key}</div>
              <div class="strat-sub muted">{label}</div>
            </div>
            <div class="cells">{cells}</div>
          </div>
        """

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Return Distributions</title>
<style>{BASE_CSS}
  .strat-row {{ display: grid; grid-template-columns: 240px 1fr; gap: 16px; margin-bottom: 18px;
    background: #141a22; border: 1px solid #1f2937; border-radius: 12px; overflow: hidden; }}
  .strat-head {{ padding: 18px 20px; display: flex; flex-direction: column; justify-content: center; }}
  .strat-name {{ font-weight: 600; font-size: 15px; margin-bottom: 3px; }}
  .strat-sub {{ font-size: 12px; }}
  .cells {{ display: grid; grid-template-columns: repeat(3, 1fr); border-left: 1px solid #1f2937; }}
  .cell {{ padding: 16px 18px; border-right: 1px solid #1f2937; }}
  .cell:last-child {{ border-right: 0; }}
  .cell .sess-lbl {{ color: #7a8699; font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 10px; }}
  .cell .stats {{ display: flex; gap: 12px; font-size: 11px; margin-top: 6px; flex-wrap: wrap; }}
  .cell .range {{ font-size: 10px; margin-top: 2px; }}
  .empty-cell {{ display: flex; align-items: center; justify-content: center; }}
  .legend {{ color: #7a8699; font-size: 12px; margin: 12px 0 24px; }}
  .legend .swatch {{ display: inline-block; width: 10px; height: 10px; vertical-align: middle; border-radius: 2px; margin-right: 5px; }}
</style></head>
<body>
<div class="wrap">
  {NAV_HTML}
  <h1>Return Distributions <span class="sub">per-trade % return shape</span></h1>
  <div class="meta">Each histogram = the distribution of returns across all trades. Reveals "edge shape" — tight + positive mean is good; fat left tail is dangerous.</div>
  <div class="legend">
    <span><span class="swatch" style="background:#4ade80"></span>winners (right of dashed zero line)</span>
    &nbsp;&nbsp;&nbsp;
    <span><span class="swatch" style="background:#374151"></span>losers</span>
    &nbsp;&nbsp;&nbsp;
    <span>μ = mean return per trade &nbsp;·&nbsp; σ = standard deviation</span>
  </div>
  {rows}
</div>
</body></html>"""
    write(html, "4_distribution.html")


# ======================================================================
# Mockup 5: Hero trade
# ======================================================================
def build_hero(all_data):
    # Find the single biggest winning trade across everything
    best = None
    for key, label, _, color in STRATEGIES:
        for sess in SESSION_ORDER:
            for t in all_data[key][sess]["trades"]:
                if best is None or t["pnl_1_mes"] > best["pnl_1_mes"]:
                    best = {**t, "strategy": key, "strategy_label": label,
                            "sess": sess, "ticker": all_data[key][sess]["ticker"],
                            "color": color}
    if best is None:
        write("<html><body>No trades found.</body></html>", "5_hero.html")
        return

    # Grab bars around the entry/exit window from the session data
    bars = all_data[best["strategy"]][best["sess"]]["bars"]
    et = pd.Timestamp(best["entry_time"])
    xt = pd.Timestamp(best["exit_time"])
    et_wall = int(et.timestamp()) + int(et.utcoffset().total_seconds())
    xt_wall = int(xt.timestamp()) + int(xt.utcoffset().total_seconds())

    # Find index of entry bar, take window around it
    entry_idx = None
    for i, b in enumerate(bars):
        if b["time"] >= et_wall:
            entry_idx = i
            break
    exit_idx = entry_idx
    for i in range(entry_idx or 0, len(bars)):
        if bars[i]["time"] >= xt_wall:
            exit_idx = i
            break

    PAD = 25
    lo = max(0, (entry_idx or 0) - PAD)
    hi = min(len(bars), (exit_idx or 0) + PAD + 1)
    window_bars = bars[lo:hi]
    markers = [
        {"time": et_wall, "position": "belowBar", "color": "#4ade80",
         "shape": "arrowUp", "text": f"BUY {best['entry']:.2f}"},
        {"time": xt_wall, "position": "aboveBar", "color": "#4ade80",
         "shape": "arrowDown", "text": f"SELL {best['exit']:.2f}"},
    ]

    duration = (xt - et).total_seconds() / 60
    pct = best["ret_pct"]

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Hero Trade</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>{BASE_CSS}
  .hero-panel {{ background: linear-gradient(135deg, #0d2818 0%, #0b0f14 100%);
    border: 1px solid #1a4d30; border-radius: 16px; padding: 36px 40px; margin-bottom: 28px; }}
  .hero-panel .label {{ color: #7a8699; font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; }}
  .hero-panel .pnl {{ font-size: 88px; font-weight: 800; color: #4ade80; letter-spacing: -0.04em;
    font-family: ui-monospace, monospace; line-height: 1; margin: 10px 0; }}
  .hero-panel .sub {{ color: #a3adbf; font-size: 17px; }}
  .hero-panel .sub b {{ color: #e8eaed; }}
  .stat-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin: 24px 0 32px; }}
  .stat {{ background: #141a22; border: 1px solid #1f2937; border-radius: 10px; padding: 16px 18px; }}
  .stat .lbl {{ color: #7a8699; font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px; }}
  .stat .v {{ font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  .chart {{ height: 460px; background: #0b0f14; border: 1px solid #1f2937; border-radius: 12px; }}
  .callouts {{ display: flex; justify-content: space-between; margin-top: 16px; gap: 20px; }}
  .callout {{ flex: 1; background: #141a22; border-left: 3px solid #4ade80; padding: 14px 18px;
    border-radius: 6px; font-size: 13px; color: #a3adbf; }}
  .callout b {{ color: #e8eaed; }}
</style></head>
<body>
<div class="wrap">
  {NAV_HTML}
  <h1>Hero Trade <span class="sub">the single best winner</span></h1>

  <div class="hero-panel">
    <div class="label">Biggest Single Winner · 1 MES</div>
    <div class="pnl">+${best['pnl_1_mes']:,.2f}</div>
    <div class="sub"><b>{best['strategy']}</b> · <b>{best['ticker']}</b> · {SESSION_LABELS[best['sess']]}</div>
  </div>

  <div class="stat-row">
    <div class="stat"><div class="lbl">Return</div><div class="v num pos">+{pct:.3f}%</div></div>
    <div class="stat"><div class="lbl">Entry</div><div class="v num">{best['entry']:.2f}</div></div>
    <div class="stat"><div class="lbl">Exit</div><div class="v num">{best['exit']:.2f}</div></div>
    <div class="stat"><div class="lbl">Duration</div><div class="v num">{duration:.0f} min</div></div>
    <div class="stat"><div class="lbl">1 ES equivalent</div>
      <div class="v num pos">${best.get('es_points', 0) * 50:,.0f}</div></div>
  </div>

  <div class="chart" id="hero_chart"></div>

  <div class="callouts">
    <div class="callout"><b>Entry:</b> {best['entry_time'][:16]} at {best['entry']:.2f}.
      Strategy signal fired; position opened.</div>
    <div class="callout"><b>Exit:</b> {best['exit_time'][:16]} at {best['exit']:.2f} via
      <b>{best['reason']}</b>.</div>
    <div class="callout"><b>Replicated:</b> 3 MES = <b>+${best['pnl_1_mes']*3:,.0f}</b>,
      5 MES = <b>+${best['pnl_1_mes']*5:,.0f}</b>, 1 ES = <b>+${best['pnl_1_mes']*10:,.0f}</b>.</div>
  </div>
</div>

<script>
  const BARS = {json.dumps(window_bars)};
  const MARKERS = {json.dumps(markers)};
  const chart = LightweightCharts.createChart(document.getElementById('hero_chart'), {{
    layout: {{ background: {{ color: '#0b0f14' }}, textColor: '#a3adbf' }},
    grid: {{ vertLines: {{ color: '#1a2230' }}, horzLines: {{ color: '#1a2230' }} }},
    timeScale: {{ timeVisible: true, secondsVisible: false, borderColor: '#1a2230' }},
    rightPriceScale: {{ borderColor: '#1a2230' }},
    crosshair: {{ mode: 1 }},
    autoSize: true,
  }});
  const candles = chart.addCandlestickSeries({{
    upColor: '#4ade80', downColor: '#f87171',
    borderUpColor: '#4ade80', borderDownColor: '#f87171',
    wickUpColor: '#4ade80', wickDownColor: '#f87171',
  }});
  candles.setData(BARS);
  candles.setMarkers(MARKERS);
  chart.timeScale().fitContent();
</script>
</body></html>"""
    write(html, "5_hero.html")


# ======================================================================
# Index page
# ======================================================================
def build_index():
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Backtest Mockups</title>
<style>{BASE_CSS}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 18px; margin-top: 40px; }}
  .tile {{ background: #141a22; border: 1px solid #1f2937; border-radius: 14px;
    padding: 28px 26px; text-decoration: none; color: #e8eaed; display: block; transition: all 0.15s; }}
  .tile:hover {{ border-color: #3b82f6; transform: translateY(-2px); }}
  .tile .n {{ color: #60a5fa; font-size: 13px; font-weight: 600; letter-spacing: 0.08em; }}
  .tile h3 {{ margin: 8px 0 8px; font-size: 22px; letter-spacing: -0.01em; }}
  .tile p {{ color: #a3adbf; font-size: 13px; line-height: 1.5; margin: 0; }}
</style></head>
<body>
<div class="wrap">
  <h1>Backtest Presentation Mockups <span class="sub">5 concepts</span></h1>
  <div class="meta">Five visual directions for turning the backtest output into a polished presentation. Each is fully self-contained HTML.</div>
  <div class="grid">
    <a class="tile" href="1_equity.html">
      <div class="n">01</div><h3>Equity Curves</h3>
      <p>Cumulative $ P&L over time per strategy &times; session. The classic "up-and-to-the-right" quant chart — most impactful single visual.</p>
    </a>
    <a class="tile" href="2_dashboard.html">
      <div class="n">02</div><h3>Scoreboard Dashboard</h3>
      <p>KPI hero tiles + a 4 &times; 3 strategy &times; session grid colored by $ P&L. "Here's the scoreboard → click in for detail."</p>
    </a>
    <a class="tile" href="3_dark.html">
      <div class="n">03</div><h3>Dark Quant Theme</h3>
      <p>Polished dark-theme deep-dive of one strategy (BB Bidirectional). Goes from "internal tool" to "hedge fund pitch."</p>
    </a>
    <a class="tile" href="4_distribution.html">
      <div class="n">04</div><h3>Return Distributions</h3>
      <p>4 &times; 3 grid of histograms — the shape of every edge. Shows whether wins are tight clusters or fat-tailed.</p>
    </a>
    <a class="tile" href="5_hero.html">
      <div class="n">05</div><h3>Hero Trade</h3>
      <p>Zoom into the single best winning trade with annotated candles. One great screenshot = memorable slide.</p>
    </a>
  </div>
</div>
</body></html>"""
    write(html, "index.html")


def write(html: str, filename: str):
    path = os.path.join(OUT, filename)
    with open(path, "w") as f:
        f.write(html)
    print(f"Wrote {path}")


def main():
    print("Gathering backtest data...")
    data = gather()
    print("\nBuilding mockups...")
    build_equity(data)
    build_dashboard(data)
    build_dark(data)
    build_distribution(data)
    build_hero(data)
    build_index()
    print(f"\nDone. Open: {os.path.join(OUT, 'index.html')}")


if __name__ == "__main__":
    main()
