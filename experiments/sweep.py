"""Parameter sweep example — VectorBT's superpower.

Tests every (fast, slow) SMA combo in parallel and prints the top 10 by Sharpe.
"""
import numpy as np
import pandas as pd
import vectorbt as vbt
from data import close

price = close("SPY", start="2010-01-01")

fast_windows = np.arange(5, 60, 5)
slow_windows = np.arange(50, 250, 10)

fast_ma = vbt.MA.run(price, fast_windows, short_name="fast")
slow_ma = vbt.MA.run(price, slow_windows, short_name="slow")

entries = fast_ma.ma_crossed_above(slow_ma)
exits = fast_ma.ma_crossed_below(slow_ma)

pf = vbt.Portfolio.from_signals(price, entries, exits, freq="1D", init_cash=10_000, fees=0.0005)

results = pd.DataFrame({
    "total_return_%": pf.total_return() * 100,
    "sharpe": pf.sharpe_ratio(),
    "max_dd_%": pf.max_drawdown() * 100,
})
print("Top 10 by Sharpe:\n")
print(results.sort_values("sharpe", ascending=False).head(10).round(2).to_string())
