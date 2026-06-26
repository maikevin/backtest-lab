"""Generate intraday_report.html with synthetic 5m data — no deps required."""
import json
import math
import os
import random
from datetime import datetime, timedelta

OUT = os.path.join(os.path.dirname(__file__), "intraday_report.html")
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "intraday_report.py")

random.seed(7)

# Build 59 weekdays of 5m bars across 3 sessions
SESSION_BARS = {
    "pre":     12 * (6 - 1) - 6,    # 01:00–06:30 ≈ 66 bars/day
    "regular": 12 * (13 - 6) - 6,   # 06:30–13:00 ≈ 78 bars/day
    "post":    12 * 12,             # 13:00 → 01:00 next day = 144 bars/day
}
DAYS = 59


def gen_session(key, mu_ann, sig_ann, n_per_day):
    bars = []
    dates = []
    val = 10000.0
    dt = 1 / (252 * n_per_day)
    base = datetime(2026, 2, 11, 1, 0)
    for day in range(DAYS):
        for b in range(n_per_day):
            shock = random.gauss(0, 1)
            ret = (mu_ann - 0.5 * sig_ann ** 2) * dt + sig_ann * math.sqrt(dt) * shock
            val *= math.exp(ret)
            bars.append(round(val, 2))
            t = base + timedelta(days=day, minutes=5 * b)
            dates.append(t.strftime("%Y-%m-%d %H:%M"))
    return dates, bars


def stats_from_curve(equity, n_per_year):
    total = (equity[-1] / equity[0] - 1) * 100
    rets = [equity[i] / equity[i-1] - 1 for i in range(1, len(equity))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    sd = math.sqrt(var)
    sharpe = (mean / sd) * math.sqrt(n_per_year) if sd > 0 else 0
    peak = equity[0]; max_dd = 0
    for v in equity:
        peak = max(peak, v)
        max_dd = min(max_dd, v / peak - 1)
    return {
        "total_return_pct": round(total, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "win_rate_pct": round(random.uniform(45, 65), 2),
        "trades": random.randint(15, 200),
    }


# Different vol/drift profiles per session — pre and post tend to be thinner & noisier
session_configs = {
    "pre":     {"label": "Pre-Market (01:00–06:30 PST)",  "mu": 0.04, "sig": 0.22},
    "regular": {"label": "Regular Hours (06:30–13:00 PST)", "mu": 0.11, "sig": 0.14},
    "post":    {"label": "After-Hours (13:00–01:00 PST, overnight)", "mu": 0.06, "sig": 0.20},
}

strat_offsets = [
    ("Buy & Hold",     1.00, 1.00),
    ("SMA 50/200",     0.85, 0.75),
    ("SMA 20/50",      0.70, 0.85),
    ("RSI 14 (30/70)", 0.55, 0.70),
    ("Bollinger 20/2", 0.75, 0.80),
    ("VWAP Fade 2σ",   1.20, 0.65),
    ("ORB 15-min",     1.35, 0.80),
    ("RSI(2) Connors", 1.10, 0.60),
]

sessions_payload = []
for key, cfg in session_configs.items():
    n_per_day = SESSION_BARS[key]
    n_per_year = n_per_day * 252
    base_dates, _ = gen_session(key, cfg["mu"], cfg["sig"], n_per_day)
    strats = []
    for i, (name, mu_mult, sig_mult) in enumerate(strat_offsets):
        random.seed(7 + i * 11 + hash(key) % 1000)
        _, equity = gen_session(key, cfg["mu"] * mu_mult, cfg["sig"] * sig_mult, n_per_day)
        st = stats_from_curve(equity, n_per_year)
        if name == "Buy & Hold":
            st["trades"] = 1
            st["win_rate_pct"] = 100.0
        strats.append({"name": name, "stats": st, "equity": equity})

    sessions_payload.append({
        "key": key,
        "label": cfg["label"],
        "dates": base_dates,
        "strategies": strats,
    })

payload = {
    "ticker": "SPY (DEMO DATA)",
    "interval": "5m",
    "sessions": sessions_payload,
}

with open(TEMPLATE_PATH) as f:
    src = f.read()
template = src.split('TEMPLATE = r"""')[1].split('"""\n', 1)[0]

html = template.replace("__DATA__", json.dumps(payload))
with open(OUT, "w") as f:
    f.write(html)
print(f"Wrote {OUT}")
