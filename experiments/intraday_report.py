"""Run baseline strategies separately on pre/regular/post sessions and emit HTML.

For each session, we treat the close-price series of that session as a continuous
market and run each strategy on it. This isolates how each strategy performs
within that specific time-of-day regime.
"""
import json
import os
from intraday_data import load_intraday
from strategies import sma_crossover, rsi_mean_reversion, bollinger_breakout, buy_and_hold
from intraday_strategies import vwap_fade, opening_range_breakout, rsi2_connors

TICKER = "SPY"
DAYS = 59
OUT = os.path.join(os.path.dirname(__file__), "intraday_report.html")
SESSIONS = [
    ("pre",     "Pre-Market (01:00–06:30 PST)"),
    ("regular", "Regular Hours (06:30–13:00 PST)"),
    ("post",    "After-Hours (13:00–01:00 PST, overnight)"),
]


def stats(pf) -> dict:
    return {
        "total_return_pct": round(pf.total_return() * 100, 2),
        "sharpe": round(pf.sharpe_ratio(), 2),
        "max_dd_pct": round(pf.max_drawdown() * 100, 2),
        "win_rate_pct": round(pf.trades.win_rate() * 100, 2) if pf.trades.count() > 0 else 0.0,
        "trades": int(pf.trades.count()),
    }


def equity_curve(pf) -> list:
    return [round(float(v), 2) for v in pf.value().values]


def run_session(sub: "pd.DataFrame"):
    price = sub["Close"]
    runs = {
        "Buy & Hold":     buy_and_hold(price),
        "SMA 50/200":     sma_crossover(price, 50, 200),
        "SMA 20/50":      sma_crossover(price, 20, 50),
        "RSI 14 (30/70)": rsi_mean_reversion(price, 14, 30, 70),
        "Bollinger 20/2": bollinger_breakout(price, 20, 2.0),
        "VWAP Fade 2σ":   vwap_fade(sub, 2.0),
        "ORB 15-min":     opening_range_breakout(sub, or_bars=3),
        "RSI(2) Connors": rsi2_connors(sub, 2, 200, 10, 70),
    }
    return [
        {"name": name, "stats": stats(pf), "equity": equity_curve(pf)}
        for name, pf in runs.items()
    ]


def main():
    df = load_intraday(TICKER, days=DAYS)
    print(f"Loaded {len(df)} 5m bars from {df.index[0]} to {df.index[-1]}")

    sessions_payload = []
    for key, label in SESSIONS:
        sub = df[df["session"] == key]
        if len(sub) < 250:
            print(f"  skipping {key}: only {len(sub)} bars (need ≥ 250 for SMA200)")
            continue
        print(f"  {key}: {len(sub)} bars")
        sessions_payload.append({
            "key": key,
            "label": label,
            "dates": [d.strftime("%Y-%m-%d %H:%M") for d in sub.index],
            "strategies": run_session(sub),
        })

    payload = {
        "ticker": TICKER,
        "interval": "5m",
        "sessions": sessions_payload,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"\nWrote {OUT}")
    print(f"Open: file://{OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Intraday Sessions</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:0 0 12px; font-size:16px; color:var(--ink); }
  .sub { color:var(--muted); margin-bottom:24px; }
  .session { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  .chart-wrap { position:relative; height:360px; margin-bottom:16px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:8px 12px; border-bottom:1px solid #21262d; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
</style>
</head>
<body>
  <h1>Backtest Lab — Intraday Sessions</h1>
  <div class="sub" id="sub"></div>
  <div id="sessions"></div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#ffd700","#00d4ff","#ff6ec7"];

document.getElementById("sub").textContent =
  `${DATA.ticker} • ${DATA.interval} bars • $10,000 starting capital • each session backtested independently`;

const cell = (v, suffix="", colorize=false) => {
  const cls = colorize ? (v >= 0 ? "pos" : "neg") : "";
  return `<td class="${cls}">${v}${suffix}</td>`;
};

const container = document.getElementById("sessions");

DATA.sessions.forEach((sess, sIdx) => {
  const wrap = document.createElement("div");
  wrap.className = "session";
  wrap.innerHTML = `
    <h2>${sess.label} — ${sess.dates.length} bars</h2>
    <div class="chart-wrap"><canvas id="chart-${sess.key}"></canvas></div>
    <table>
      <thead><tr>
        <th>Strategy</th><th>Total Return</th><th>Sharpe</th><th>Max DD</th><th>Win Rate</th><th>Trades</th>
      </tr></thead>
      <tbody id="tbody-${sess.key}"></tbody>
    </table>`;
  container.appendChild(wrap);

  const tbody = document.getElementById(`tbody-${sess.key}`);
  sess.strategies.forEach((s, i) => {
    const st = s.stats;
    tbody.insertAdjacentHTML("beforeend",
      `<tr>
        <td><span style="color:${COLORS[i]}">●</span> ${s.name}</td>
        ${cell(st.total_return_pct, "%", true)}
        ${cell(st.sharpe)}
        ${cell(st.max_dd_pct, "%", true)}
        ${cell(st.win_rate_pct, "%")}
        ${cell(st.trades)}
      </tr>`);
  });

  const stride = Math.max(1, Math.floor(sess.dates.length / 500));
  const labels = sess.dates.filter((_, i) => i % stride === 0);
  const datasets = sess.strategies.map((s, i) => ({
    label: s.name,
    data: s.equity.filter((_, j) => j % stride === 0),
    borderColor: COLORS[i],
    borderWidth: 1.5,
    pointRadius: 0,
    tension: 0,
  }));

  new Chart(document.getElementById(`chart-${sess.key}`), {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: "#e6edf3", boxWidth: 12 } },
      },
      scales: {
        x: { ticks: { color: "#7d8590", maxTicksLimit: 8 }, grid: { color: "#21262d" } },
        y: { ticks: { color: "#7d8590", callback: v => "$" + v.toLocaleString() }, grid: { color: "#21262d" } },
      },
    },
  });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
