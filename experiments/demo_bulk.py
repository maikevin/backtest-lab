"""Generate bulk_report.html with synthetic universe data — no deps required."""
import json
import os
import random
import math

OUT = os.path.join(os.path.dirname(__file__), "bulk_report.html")
TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "bulk_run.py")

random.seed(11)

# Realistic-sized hardcoded universe of popular US tickers (~200 unique).
# The real bulk_run.py pulls ~1000 from Wikipedia (S&P 500 + Nasdaq 100 + Russell 1000).
sample_tickers = [
    "AAPL","MSFT","GOOGL","GOOG","AMZN","META","NVDA","TSLA","BRK-B","JPM","V","MA",
    "JNJ","WMT","PG","XOM","CVX","HD","BAC","KO","PEP","ABBV","COST","MRK","TMO",
    "ABT","AVGO","ACN","NKE","CRM","TXN","LIN","DHR","NEE","ADBE","CSCO","MCD","WFC",
    "DIS","PM","UPS","RTX","INTC","AMD","CAT","UNH","SPGI","BA","GS","HON","IBM","T",
    "VZ","ORCL","QCOM","INTU","NOW","AMAT","SBUX","BLK","AXP","DE","LOW","ELV","BKNG",
    "ADP","GILD","PLD","ISRG","MDLZ","C","CB","SYK","MMC","TJX","REGN","VRTX","ZTS",
    "PYPL","SCHW","SO","CME","DUK","BSX","SLB","CI","PGR","MO","EOG","BDX","ETN","EQIX",
    "ITW","FI","APD","NSC","ICE","CL","FCX","SHW","CSX","WM","HUM","FDX","NOC","GD",
    "EMR","TGT","PNC","MMM","USB","HCA","MCK","AON","KLAC","LRCX","SNPS","CDNS","MAR",
    "ORLY","CMG","PSA","MNST","ADI","MCO","ROP","AJG","AIG","TFC","COF","TRV","BK",
    "AFL","ALL","MET","PRU","HIG","FIS","ROST","DG","DLTR","KMB","GIS","K","HSY","MKC",
    "STZ","TAP","CPB","CAG","CLX","CHD","EL","TROW","NTRS","STT","RF","FITB","HBAN",
    "KEY","CFG","ZION","CMA","SIVB","EBAY","ETSY","SNAP","PINS","ROKU","SQ","SHOP",
    "UBER","LYFT","DASH","ABNB","DDOG","SNOW","CRWD","ZS","NET","OKTA","MDB","TEAM",
    "ZM","DOCU","TWLO","HUBS","WDAY","VEEV","SPLK","PANW","FTNT","CYBR","NTAP","ANET",
    "JNPR","FFIV","KEYS","TER","MCHP","ON","SWKS","QRVO","ENPH","SEDG","FSLR","RUN",
    "PLUG","BE","CHPT","RIVN","LCID","F","GM","STLA","HMC","TM","NIO","XPEV","LI",
]
N_TICKERS = len(sample_tickers)


def synth_strategy(name, mu_sharpe, sd_sharpe, mu_return, sd_return, n=N_TICKERS):
    sharpes = [random.gauss(mu_sharpe, sd_sharpe) for _ in range(n)]
    returns = [random.gauss(mu_return, sd_return) for _ in range(n)]
    rows = []
    for i in range(n):
        rows.append({"ticker": sample_tickers[i], "sharpe": sharpes[i], "return_pct": returns[i]})

    top = sorted(rows, key=lambda r: r["sharpe"], reverse=True)[:10]
    pos = sum(1 for s in sharpes if s > 0)
    return {
        "name": name,
        "n_tickers": n,
        "mean_sharpe": round(sum(sharpes) / n, 3),
        "median_sharpe": round(sorted(sharpes)[n // 2], 3),
        "pct_positive_sharpe": round(pos / n * 100, 1),
        "pct_beat_buyhold": 0,  # filled below
        "mean_return_pct": round(sum(returns) / n, 2),
        "sharpe_distribution": [round(s, 2) for s in sharpes],
        "top_10": [{"ticker": t["ticker"], "sharpe": round(t["sharpe"], 2),
                    "return_pct": round(t["return_pct"], 1)} for t in top],
    }


# Synthetic profiles per strategy — buy & hold sets the bar
configs = [
    ("Buy & Hold",     0.65, 0.45,  280, 220),
    ("SMA 50/200",     0.55, 0.55,  180, 200),
    ("SMA 20/50",      0.42, 0.60,  140, 210),
    ("RSI 14 (30/70)", 0.30, 0.50,   90, 150),
    ("Bollinger 20/2", 0.38, 0.55,  120, 180),
    ("RSI(2) Connors", 0.72, 0.50,  220, 190),
]

results = [synth_strategy(*c) for c in configs]

# Compute % beat B&H synthetically
bh_mean = results[0]["mean_sharpe"]
for r in results:
    r["pct_beat_buyhold"] = round(sum(1 for s in r["sharpe_distribution"] if s > bh_mean) / r["n_tickers"] * 100, 1)

results.sort(key=lambda r: r["mean_sharpe"], reverse=True)

payload = {
    "universe_size": N_TICKERS,
    "start": "2010-01-01",
    "end": "2026-04-10",
    "results": results,
}

with open(TEMPLATE_PATH) as f:
    src = f.read()
template = src.split('TEMPLATE = r"""')[1].split('"""\n', 1)[0]

html = template.replace("__DATA__", json.dumps(payload))
with open(OUT, "w") as f:
    f.write(html)
print(f"Wrote {OUT}")
