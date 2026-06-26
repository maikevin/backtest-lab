"""Static-site builder behind ``bt build-site``.

Runs every registered strategy on the day session (bundled sample by default,
net of fees), then writes a lean ``docs/`` site: a leaderboard index, one page
per strategy, the shared stylesheet, and a standalone leaderboard SVG for the
README. Deterministic and offline when using the sample.
"""
import os

import pandas as pd

from .. import data, engine
from .. import strategies as _strategies  # noqa: F401  (populate registry)
from ..sessions import PRESETS
from ..strategy import get, names
from .charts import leaderboard_svg
from .template import render_dashboard, render_strategy_page, render_studies
from .theme import THEME_CSS

_PKG = os.path.dirname(os.path.dirname(__file__))
SAMPLE_5M = os.path.join(_PKG, "sample_data", "SPY_5m_sample.parquet")
SAMPLE_1D = os.path.join(_PKG, "sample_data", "SPY_1d_sample.parquet")

# Human-readable rule text per strategy (for the strategy pages).
STRATEGY_META = {
    "rsi_vwap": "RSI(14) pullback within a VWAP-confirmed uptrend (long)",
    "bbands_long": "Bollinger 20/2σ — buy lower band, sell middle (long)",
    "bbands_short": "Bollinger 20/2σ — short upper band, cover middle (short)",
    "bbands_bidir": "Bollinger 20/2σ mean-reversion, both directions",
    "vwap": "VWAP crossover — long above, exit below (long)",
    "supertrend": "Supertrend ATR(10)×3 trend-flip follower (long)",
    "macd": "MACD 12/26/9 signal-line crossover (long)",
    "sma_cross": "Daily SMA 50/200 golden/death cross (long, continuous)",
    "rsi_meanrev": "Daily RSI(14) mean-reversion — buy <30, sell >70 (continuous)",
    "bb_breakout": "Daily Bollinger 20/2σ breakout — buy above upper, exit at mid (continuous)",
    "buy_hold": "Buy and hold from the first bar (baseline)",
}

# Showcase-only analyses (not run through the CLI engine) — the "lab" breadth.
STUDIES = [
    {"title": "DCA & dip-buying",
     "question": "Does dollar-cost-averaging or buying RSI dips beat a single lump sum?",
     "method": "Lump sum vs annual DCA vs RSI(14)<30 / <25 dip deployment, scored by money-weighted IRR since the capital base changes over time.",
     "source": "dca_analysis.py"},
    {"title": "The 2024 drawdown",
     "question": "Who crashed hardest and who recovered fastest during the 2024 SPY dip?",
     "method": "Per-ticker drawdown over the 2024-07-16 peak → 2024-08-05 trough → 2024-09-19 recovery window, plus days-to-new-high and whether RSI/SMA signals helped.",
     "source": "dip_analysis.py"},
    {"title": "Momentum & trend-template",
     "question": "Which names show the strongest relative strength and trend structure?",
     "method": "Minervini/IBD trend-template screen + relative strength vs SPY, with squeeze candidates from short interest turning up.",
     "source": "momentum_scanner.py"},
    {"title": "Sector breakdown",
     "question": "How do DCA results distribute across sectors and industries?",
     "method": "Cross-references the DCA bulk results with yfinance sector/industry data into a sector report.",
     "source": "sector_analysis.py"},
]


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return path


def build_site(out_dir="docs", fees=0.0005, sample=True, days=59, capital=10000):
    """Generate the site into ``out_dir``; return the list of written paths."""
    if sample:
        df5 = pd.read_parquet(SAMPLE_5M)
        df1 = pd.read_parquet(SAMPLE_1D)
        src5 = "SPY 5m · regular-hours session · sample window"
        src1 = "SPY 1d · sample window (2014–2026)"
    else:
        df5 = data.load("SPY", interval="5m", days=days)
        df1 = data.load("SPY", interval="1d", start="2014-01-01")
        src5 = f"SPY 5m · regular-hours session · last {days} days"
        src1 = "SPY 1d · 2014–present"
    fee_label = f"net of {fees * 100:.2f}% fees"
    label5 = f"{src5} · {fee_label}"
    label1 = f"{src1} · {fee_label}"
    day = PRESETS["day"]

    results = {}            # name -> (Result, source_label)
    intraday_rows, daily_rows = [], []
    for name in names():
        strat = get(name)()
        if getattr(strat, "mode", "session") == "continuous":
            r = engine.run_continuous(strat, df1, fees=fees, capital=capital)
            daily_rows.append({"name": name, "stats": r.stats, "bh": r.bh, "verdict": r.verdict})
            results[name] = (r, label1)
        else:
            r = engine.run(strat, df5, [day], fees=fees, capital=capital)
            intraday_rows.append({"name": name, "stats": r.stats, "bh": r.bh, "verdict": r.verdict})
            results[name] = (r, label5)

    groups = [
        {"title": "Intraday session strategies", "source_label": label5, "rows": intraday_rows},
        {"title": "Daily strategies", "source_label": label1, "rows": daily_rows},
    ]

    written = [_write(os.path.join(out_dir, "assets", "theme.css"), THEME_CSS)]

    # README headline SVG = the intraday leaderboard
    ranked = sorted(intraday_rows, key=lambda x: x["stats"]["total_ret"], reverse=True)
    bh_ret = ranked[0]["bh"]["ret"] if ranked else 0.0
    items = [("buy & hold", bh_ret * 100)] + [
        (x["name"], x["stats"]["total_ret"] * 100) for x in ranked]
    written.append(_write(os.path.join(out_dir, "assets", "leaderboard.svg"),
                          leaderboard_svg(items)))

    written.append(_write(os.path.join(out_dir, "index.html"),
                          render_dashboard(groups, has_studies=True)))
    written.append(_write(os.path.join(out_dir, "studies.html"),
                          render_studies(STUDIES)))

    for name, (r, source_label) in results.items():
        meta = {"rule": STRATEGY_META.get(name, ""), "capital": capital,
                "source_label": source_label}
        written.append(_write(os.path.join(out_dir, "strategies", f"{name}.html"),
                              render_strategy_page(name, r, meta)))
    return written
