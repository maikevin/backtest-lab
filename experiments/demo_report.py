"""Generate report.html with synthetic data — no dependencies required.

Lets you preview the UI before installing vectorbt/yfinance.
"""
import json
import math
import os
import random
from datetime import date, timedelta

OUT = os.path.join(os.path.dirname(__file__), "report.html")
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "report.py")

random.seed(42)

# Build ~16 years of business days
start = date(2010, 1, 4)
end = date(2026, 4, 10)
dates = []
d = start
while d <= end:
    if d.weekday() < 5:
        dates.append(d.strftime("%Y-%m-%d"))
    d += timedelta(days=1)

n = len(dates)


def gbm(mu_annual, sigma_annual, start_val=10000):
    dt = 1 / 252
    vals = [start_val]
    for _ in range(n - 1):
        shock = random.gauss(0, 1)
        ret = (mu_annual - 0.5 * sigma_annual ** 2) * dt + sigma_annual * math.sqrt(dt) * shock
        vals.append(vals[-1] * math.exp(ret))
    return [round(v, 2) for v in vals]


def stats_from_curve(equity):
    total = (equity[-1] / equity[0] - 1) * 100
    years = n / 252
    cagr = ((equity[-1] / equity[0]) ** (1 / years) - 1) * 100
    rets = [equity[i] / equity[i-1] - 1 for i in range(1, len(equity))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    sd = math.sqrt(var)
    sharpe = (mean / sd) * math.sqrt(252) if sd > 0 else 0
    peak = equity[0]
    max_dd = 0
    for v in equity:
        peak = max(peak, v)
        max_dd = min(max_dd, v / peak - 1)
    return {
        "total_return_pct": round(total, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "win_rate_pct": round(random.uniform(45, 65), 2),
        "trades": random.randint(20, 400),
    }


configs = [
    ("Buy & Hold",     0.11, 0.16),
    ("SMA 50/200",     0.09, 0.13),
    ("SMA 20/50",      0.07, 0.15),
    ("RSI 14 (30/70)", 0.05, 0.12),
    ("Bollinger 20/2", 0.08, 0.14),
]

strategies = []
for name, mu, sig in configs:
    eq = gbm(mu, sig)
    strategies.append({"name": name, "stats": stats_from_curve(eq), "equity": eq})

# Override trade counts for Buy & Hold
strategies[0]["stats"]["trades"] = 1
strategies[0]["stats"]["win_rate_pct"] = 100.0

payload = {
    "ticker": "SPY (DEMO DATA)",
    "start": dates[0],
    "end": dates[-1],
    "dates": dates,
    "strategies": strategies,
}

# Pull the TEMPLATE string out of report.py
with open(TEMPLATE_PATH) as f:
    src = f.read()
template = src.split('TEMPLATE = r"""')[1].split('"""\n', 1)[0]

html = template.replace("__DATA__", json.dumps(payload))
with open(OUT, "w") as f:
    f.write(html)
print(f"Wrote {OUT}")
