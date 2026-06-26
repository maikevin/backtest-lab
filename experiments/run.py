"""Run all baseline strategies on SPY and print a comparison table."""
import pandas as pd
from data import close
from strategies import sma_crossover, rsi_mean_reversion, bollinger_breakout, buy_and_hold

TICKER = "SPY"
START = "2010-01-01"


def summarize(name: str, pf) -> dict:
    return {
        "strategy": name,
        "total_return_%": round(pf.total_return() * 100, 2),
        "cagr_%": round(pf.annualized_return() * 100, 2),
        "sharpe": round(pf.sharpe_ratio(), 2),
        "max_dd_%": round(pf.max_drawdown() * 100, 2),
        "win_rate_%": round(pf.trades.win_rate() * 100, 2) if pf.trades.count() > 0 else 0.0,
        "trades": int(pf.trades.count()),
    }


def main():
    price = close(TICKER, start=START)
    print(f"Loaded {TICKER}: {price.index[0].date()} → {price.index[-1].date()} ({len(price)} bars)\n")

    runs = [
        ("Buy & Hold", buy_and_hold(price)),
        ("SMA 50/200", sma_crossover(price, 50, 200)),
        ("SMA 20/50", sma_crossover(price, 20, 50)),
        ("RSI 14 (30/70)", rsi_mean_reversion(price, 14, 30, 70)),
        ("Bollinger 20/2", bollinger_breakout(price, 20, 2.0)),
    ]

    rows = [summarize(name, pf) for name, pf in runs]
    df = pd.DataFrame(rows).set_index("strategy")
    print(df.to_string())


if __name__ == "__main__":
    main()
