"""Generate a self-contained HTML report with equity curves and stats."""
import json
import os
from data import close
from strategies import sma_crossover, rsi_mean_reversion, bollinger_breakout, buy_and_hold

TICKER = "SPY"
START = "2010-01-01"
OUT = os.path.join(os.path.dirname(__file__), "report.html")


def stats(pf) -> dict:
    return {
        "total_return_pct": round(pf.total_return() * 100, 2),
        "cagr_pct": round(pf.annualized_return() * 100, 2),
        "sharpe": round(pf.sharpe_ratio(), 2),
        "max_dd_pct": round(pf.max_drawdown() * 100, 2),
        "win_rate_pct": round(pf.trades.win_rate() * 100, 2) if pf.trades.count() > 0 else 0.0,
        "trades": int(pf.trades.count()),
    }


def equity_curve(pf) -> list:
    val = pf.value()
    return [round(float(v), 2) for v in val.values]


def main():
    price = close(TICKER, start=START)
    dates = [d.strftime("%Y-%m-%d") for d in price.index]

    runs = {
        "Buy & Hold": buy_and_hold(price),
        "SMA 50/200": sma_crossover(price, 50, 200),
        "SMA 20/50": sma_crossover(price, 20, 50),
        "RSI 14 (30/70)": rsi_mean_reversion(price, 14, 30, 70),
        "Bollinger 20/2": bollinger_breakout(price, 20, 2.0),
    }

    payload = {
        "ticker": TICKER,
        "start": dates[0],
        "end": dates[-1],
        "dates": dates,
        "strategies": [
            {"name": name, "stats": stats(pf), "equity": equity_curve(pf)}
            for name, pf in runs.items()
        ],
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"Wrote {OUT}")
    print(f"Open it: file://{OUT}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtest Lab — Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#0b0e14; --panel:#141923; --ink:#e6edf3; --muted:#7d8590; --accent:#58a6ff; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; }
  .sub { color:var(--muted); margin-bottom:24px; }
  .panel { background:var(--panel); border-radius:10px; padding:20px; margin-bottom:20px; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:right; padding:10px 12px; border-bottom:1px solid #21262d; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; font-size:12px; text-transform:uppercase; letter-spacing:0.05em; }
  tbody tr:hover { background:#1c2130; }
  .pos { color:var(--good); }
  .neg { color:var(--bad); }
  .chart-wrap { position:relative; height:480px; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; margin-top:12px; font-size:12px; color:var(--muted); }
</style>
</head>
<body>
  <h1>Backtest Lab</h1>
  <div class="sub" id="sub"></div>

  <div class="panel">
    <div class="chart-wrap"><canvas id="equity"></canvas></div>
  </div>

  <div class="panel">
    <table id="stats-table">
      <thead><tr>
        <th>Strategy</th><th>Total Return</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th><th>Win Rate</th><th>Trades</th>
      </tr></thead>
      <tbody></tbody>
    </table>
  </div>

<script>
const DATA = __DATA__;
const COLORS = ["#58a6ff","#3fb950","#f0883e","#bc8cff","#f85149","#79c0ff"];

document.getElementById("sub").textContent =
  `${DATA.ticker} • ${DATA.start} → ${DATA.end} • $10,000 starting capital`;

const cell = (v, suffix="", colorize=false) => {
  const cls = colorize ? (v >= 0 ? "pos" : "neg") : "";
  return `<td class="${cls}">${v}${suffix}</td>`;
};

const tbody = document.querySelector("#stats-table tbody");
DATA.strategies.forEach((s, i) => {
  const st = s.stats;
  tbody.insertAdjacentHTML("beforeend",
    `<tr>
      <td><span style="color:${COLORS[i]}">●</span> ${s.name}</td>
      ${cell(st.total_return_pct, "%", true)}
      ${cell(st.cagr_pct, "%", true)}
      ${cell(st.sharpe)}
      ${cell(st.max_dd_pct, "%", true)}
      ${cell(st.win_rate_pct, "%")}
      ${cell(st.trades)}
    </tr>`);
});

const stride = Math.max(1, Math.floor(DATA.dates.length / 600));
const labels = DATA.dates.filter((_, i) => i % stride === 0);
const datasets = DATA.strategies.map((s, i) => ({
  label: s.name,
  data: s.equity.filter((_, j) => j % stride === 0),
  borderColor: COLORS[i],
  backgroundColor: COLORS[i] + "22",
  borderWidth: 1.5,
  pointRadius: 0,
  tension: 0,
}));

new Chart(document.getElementById("equity"), {
  type: "line",
  data: { labels, datasets },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { labels: { color: "#e6edf3" } },
      title: { display: true, text: "Equity Curves", color: "#e6edf3", font: { size: 14 } },
    },
    scales: {
      x: { ticks: { color: "#7d8590", maxTicksLimit: 10 }, grid: { color: "#21262d" } },
      y: { ticks: { color: "#7d8590", callback: v => "$" + v.toLocaleString() }, grid: { color: "#21262d" } },
    },
  },
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
