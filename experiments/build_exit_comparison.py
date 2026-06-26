"""Sweep the RSI exit target across 60/70/80/90 for the relaxed RSI+VWAP strategy.

Holds entry logic constant (RSI dipped <40 within 5 bars, now >40, close>VWAP)
and varies only the RSI exit level. Produces one comparison HTML with:
  - Summary $ P&L matrix (exit × session)
  - Trade-count matrix (trades / target / stop / forced per cell)
  - Equity curves per session, 4 lines overlaid (one per exit level)
"""
import contextlib
import io
import json
import os

import pandas as pd

import rsi_vwap_relaxed_session_backtest as m

EXIT_LEVELS = [60, 70, 80, 90]
SESSIONS = ["day", "evening", "overnight"]
SESSION_LABELS = {
    "day": "Day · 06:00–13:00 PST (SPY)",
    "evening": "Evening · 15:00–24:00 PST (ES)",
    "overnight": "Overnight · 00:00–06:00 PST (ES)",
}
COLORS = {60: "#60a5fa", 70: "#4ade80", 80: "#fbbf24", 90: "#f87171"}

OUT_HTML = os.path.join(m.EXPORTS, "rsi_vwap_exit_comparison.html")


def equity_curve(trades):
    items = sorted(trades, key=lambda t: t["exit_time"])
    pts, cum = [], 0.0
    for t in items:
        cum += t["pnl_1_mes"]
        ts = pd.Timestamp(t["exit_time"])
        wall = int(ts.timestamp()) + int(ts.utcoffset().total_seconds())
        pts.append({"t": wall, "v": round(cum, 2)})
    return pts


def run_variant(level):
    m.EXIT_LEVEL = level
    m.OUT_HTML = os.path.join(m.EXPORTS, f"__tmp_exit_{level}.html")
    m.TITLE_SUFFIX = f" · exit {level}"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = m.run()
    try:
        os.remove(m.OUT_HTML)
    except OSError:
        pass
    return r


def build():
    data = {lvl: run_variant(lvl) for lvl in EXIT_LEVELS}

    # Per-variant: per-session stats + total
    grid = {}
    best = {"val": -1e18}
    for lvl, r in data.items():
        totals = {"pnl_1mes": 0, "pnl_1es": 0, "n": 0, "target": 0, "stop": 0, "forced": 0}
        sessions = {}
        for sess in SESSIONS:
            s = r[sess]["stats"]
            cell = {
                "pnl_1mes": s["pnl_usd"]["1_MES"],
                "pnl_1es":  s["pnl_usd"]["1_ES"],
                "win_rate": s["win_rate"],
                "n": s["n"],
                "target": s["target_hit"],
                "stop": s["stopped"],
                "forced": s["forced"],
                "ret_pct": s["total_ret_pct"],
            }
            sessions[sess] = cell
            totals["pnl_1mes"] += cell["pnl_1mes"]
            totals["pnl_1es"] += cell["pnl_1es"]
            totals["n"] += cell["n"]
            totals["target"] += cell["target"]
            totals["stop"] += cell["stop"]
            totals["forced"] += cell["forced"]
            if cell["pnl_1mes"] > best["val"]:
                best = {"val": cell["pnl_1mes"], "pnl_1es": cell["pnl_1es"],
                        "level": lvl, "sess": sess}
        grid[lvl] = {"sessions": sessions, "totals": totals}

    # Equity curves per session, 4 lines
    curves_per_session = {}
    for sess in SESSIONS:
        curves_per_session[sess] = [
            {
                "level": lvl, "color": COLORS[lvl],
                "points": equity_curve(data[lvl][sess]["trades"]),
            }
            for lvl in EXIT_LEVELS
        ]

    # ---- Build HTML ----
    def fmt_usd(v, emphasis=False):
        cls = "pos" if v >= 0 else "neg"
        sign = "+" if v >= 0 else ""
        return f'<span class="num {cls}{" big" if emphasis else ""}">{sign}${v:,.0f}</span>'

    # PNL matrix (1 MES)
    pnl_rows_mes = ""
    pnl_rows_es = ""
    count_rows = ""
    for lvl in EXIT_LEVELS:
        g = grid[lvl]
        pnl_row = f'<tr><th>RSI &gt; {lvl}</th>'
        es_row = f'<tr><th>RSI &gt; {lvl}</th>'
        cnt_row = f'<tr><th>RSI &gt; {lvl}</th>'
        for sess in SESSIONS:
            c = g["sessions"][sess]
            pnl_row += f'<td>{fmt_usd(c["pnl_1mes"])}</td>'
            es_row  += f'<td>{fmt_usd(c["pnl_1es"])}</td>'
            cnt_row += (f'<td class="num">{c["n"]} <span class="muted">/ '
                        f'<span class="pos">{c["target"]}T</span> '
                        f'<span class="neg">{c["stop"]}S</span> '
                        f'<span class="muted">{c["forced"]}F</span></span></td>')
        pnl_row += f'<td class="total">{fmt_usd(g["totals"]["pnl_1mes"], emphasis=True)}</td></tr>'
        es_row  += f'<td class="total">{fmt_usd(g["totals"]["pnl_1es"], emphasis=True)}</td></tr>'
        cnt_row += (f'<td class="total num">{g["totals"]["n"]} '
                    f'<span class="muted">/ <span class="pos">{g["totals"]["target"]}T</span> '
                    f'<span class="neg">{g["totals"]["stop"]}S</span> '
                    f'<span class="muted">{g["totals"]["forced"]}F</span></span></td></tr>')
        pnl_rows_mes += pnl_row
        pnl_rows_es += es_row
        count_rows += cnt_row

    # Equity-curve host divs per session
    chart_cards = ""
    for sess in SESSIONS:
        chart_cards += f"""
          <div class="chart-card">
            <h3>{SESSION_LABELS[sess]}</h3>
            <div class="chart-desc">Running $ P&amp;L — 1 MES contract — comparing RSI exit targets</div>
            <canvas id="chart_{sess}"></canvas>
          </div>
        """

    charts_data = {sess: curves_per_session[sess] for sess in SESSIONS}

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>RSI+VWAP — Exit Target Sweep</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns/dist/chartjs-adapter-date-fns.bundle.min.js"></script>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1120px; margin: 30px auto; padding: 0 20px; color: #222; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; letter-spacing: -0.01em; }}
  .sub {{ color: #666; font-weight: 400; font-size: 15px; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 28px; }}
  h2 {{ font-size: 17px; margin: 30px 0 10px; }}
  .hero {{ background: linear-gradient(135deg, #f0fdf4, #ffffff); border: 1px solid #c6f0d6; border-radius: 12px; padding: 22px 26px; margin-bottom: 28px; }}
  .hero .lbl {{ color: #46684f; font-size: 11px; text-transform: uppercase; letter-spacing: 0.1em; }}
  .hero .big {{ font-size: 44px; font-weight: 700; color: #1a7f37; letter-spacing: -0.02em; font-family: ui-monospace, monospace; margin: 4px 0; }}
  .hero .detail {{ color: #555; font-size: 14px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 8px; }}
  th, td {{ padding: 8px 12px; text-align: right; border-bottom: 1px solid #eee; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{ background: #f7f7f9; font-weight: 600; color: #333; }}
  td.total, th.total {{ background: #fafafa; border-left: 2px solid #ccc; }}
  .num {{ font-family: ui-monospace, 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}
  .num.big {{ font-weight: 700; font-size: 14px; }}
  .pos {{ color: #1a7f37; }}
  .neg {{ color: #c23030; }}
  .muted {{ color: #888; font-size: 11px; }}
  .chart-card {{ background: #fff; border: 1px solid #e5e5e5; border-radius: 10px; padding: 16px 20px 10px; margin-bottom: 18px; }}
  .chart-card h3 {{ margin: 0 0 4px; font-size: 15px; font-weight: 600; }}
  .chart-card .chart-desc {{ color: #7a8699; font-size: 12px; margin-bottom: 10px; }}
  .chart-card canvas {{ height: 260px !important; width: 100% !important; }}
  .note {{ background: #fffbeb; border-left: 4px solid #fbbf24; padding: 12px 16px; border-radius: 4px; font-size: 13px; color: #5b4a11; margin: 20px 0; }}
  .legend {{ display: flex; gap: 16px; margin-top: 8px; font-size: 12px; }}
  .legend .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; margin-right: 5px; }}
</style></head>
<body>
<h1>RSI + VWAP — Exit Target Sweep <span class="sub">(RSI&gt;60 vs 70 vs 80 vs 90)</span></h1>
<div class="meta">
  Entry held constant: RSI dipped &lt;40 in last 5 bars, now &gt;40, close &gt; VWAP. Only the RSI exit target varies below.
  · ~60 days of 5-min bars · Long only · Per-session VWAP reset · Force-exit 10 min after session end.
</div>

<div class="hero">
  <div class="lbl">Best combo</div>
  <div class="big">+${best['val']:,.0f} <span class="num" style="font-size: 22px; color: #555;">/ 1 MES &nbsp;·&nbsp; +${best['pnl_1es']:,.0f} / 1 ES</span></div>
  <div class="detail">RSI&gt;{best['level']} exit target · {SESSION_LABELS[best['sess']]}</div>
</div>

<h2>$ P&amp;L — 1 MES contract</h2>
<table>
  <thead><tr><th>Exit target</th><th>Day (SPY)</th><th>Evening (ES)</th><th>Overnight (ES)</th><th class="total">Net (all 3)</th></tr></thead>
  <tbody>{pnl_rows_mes}</tbody>
</table>

<h2>$ P&amp;L — 1 ES contract</h2>
<table>
  <thead><tr><th>Exit target</th><th>Day (SPY)</th><th>Evening (ES)</th><th>Overnight (ES)</th><th class="total">Net (all 3)</th></tr></thead>
  <tbody>{pnl_rows_es}</tbody>
</table>

<h2>Trade count breakdown <span class="muted">(total / T=targets · S=VWAP stops · F=forced exits)</span></h2>
<table>
  <thead><tr><th>Exit target</th><th>Day</th><th>Evening</th><th>Overnight</th><th class="total">Net</th></tr></thead>
  <tbody>{count_rows}</tbody>
</table>

<div class="note">
  <b>Reading the numbers:</b> raising the exit target trades <b>win rate</b> for <b>per-trade size</b>.
  Target count drops as target gets harder to reach; some of those trades now stop out instead.
  The optimal level depends on how far the market's upside actually runs before a VWAP break.
</div>

<h2>Equity curves per session</h2>
{chart_cards}

<div class="legend">
  <span><span class="dot" style="background:#60a5fa"></span>RSI&gt;60</span>
  <span><span class="dot" style="background:#4ade80"></span>RSI&gt;70</span>
  <span><span class="dot" style="background:#fbbf24"></span>RSI&gt;80</span>
  <span><span class="dot" style="background:#f87171"></span>RSI&gt;90</span>
</div>

<script>
  const CHARTS = {json.dumps(charts_data)};
  for (const sess of Object.keys(CHARTS)) {{
    const ctx = document.getElementById('chart_' + sess).getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        datasets: CHARTS[sess].map(s => ({{
          label: 'RSI>' + s.level,
          data: s.points.map(p => ({{x: p.t * 1000, y: p.v}})),
          borderColor: s.color, backgroundColor: s.color + '22',
          borderWidth: 2, pointRadius: 0, tension: 0.1,
        }})),
      }},
      options: {{
        responsive: true, maintainAspectRatio: false,
        interaction: {{ mode: 'index', intersect: false }},
        scales: {{
          x: {{ type: 'time', time: {{ unit: 'day' }}, grid: {{ color: '#f0f0f0' }} }},
          y: {{ grid: {{ color: '#f0f0f0' }}, ticks: {{ callback: v => '$' + v.toLocaleString() }} }},
        }},
        plugins: {{
          legend: {{ labels: {{ font: {{ size: 12 }} }} }},
          tooltip: {{ callbacks: {{ label: ctx => ctx.dataset.label + ': $' + ctx.parsed.y.toLocaleString() }} }},
        }},
      }}
    }});
  }}
</script>
</body></html>"""

    with open(OUT_HTML, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT_HTML}")


if __name__ == "__main__":
    build()
