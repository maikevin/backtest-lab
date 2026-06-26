# backtest-lab

A small, reusable backtesting lab for signal strategies on equities and
futures. A strategy declares only its entry/exit rules; the engine owns the
generic machinery (session splitting, force-exit, fees, position sizing, trade
extraction, and metrics) — and every result is reported next to a buy & hold
baseline so the verdict is honest.

> **Educational use only — not financial advice.**

## Results: do popular intraday strategies beat just holding?

Seven classic intraday strategies, backtested on SPY 5-minute bars (regular-hours
session) through the same engine, **net of 0.05% fees per leg**:

![Strategy leaderboard — net of fees, every strategy lagged buy & hold](docs/assets/leaderboard.svg)

| Strategy | Trades | Net return |
|---|--:|--:|
| **buy & hold** | — | **+3.31%** |
| rsi_vwap | 5 | −0.40% |
| supertrend | 37 | −3.00% |
| bbands_long | 56 | −3.81% |
| bbands_short | 68 | −8.11% |
| vwap | 123 | −10.07% |
| macd | 128 | −10.78% |
| bbands_bidir | 123 | −12.06% |

**The takeaway:** none beat buy & hold, and the more a strategy trades, the more
fees erode it. Gross of fees several look marginally positive — fees are what
turn them negative.

The dashboard also runs a **daily** leaderboard (classic SMA-cross, RSI
mean-reversion, Bollinger-breakout, and buy & hold on ~12 years of daily SPY),
so you can compare the intraday and long-horizon stories side by side.
**[▶ Browse the full dashboard](docs/index.html)** (per-strategy equity curves +
trade logs; enable GitHub Pages on `/docs` to publish it live).

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

bt list                                   # registered strategies
bt run --strategy rsi_vwap --sample       # runs offline on bundled SPY 5m data
bt build-site                             # regenerate the docs/ dashboard
```

Run on your own market and timeframe:

```bash
bt run --strategy macd --ticker QQQ --interval 5m --days 90 --sessions day
bt run --strategy sma_cross --sample          # daily strategy on ~12y of SPY
```

Save and share a preset:

```bash
bt run --config configs/rsi_vwap_qqq.yaml     # CLI flags override YAML values
```

Bring your own strategy — any file implementing the `Strategy` interface:

```bash
bt run --strategy-file ./my_strategy.py:MyStrategy --ticker SPY --sample
```

## Writing a strategy

```python
from backtest_lab.strategy import Strategy, Signals, register

@register
class MyStrategy(Strategy):
    name = "my_strategy"
    defaults = {"lookback": 20}

    def signals(self, df, params, session=None):
        sma = df["Close"].rolling(params["lookback"]).mean()
        long_entry = (df["Close"] > sma) & (df["Close"].shift(1) <= sma.shift(1))
        long_exit = (df["Close"] < sma) & (df["Close"].shift(1) >= sma.shift(1))
        return Signals(long_entry.fillna(False), long_exit.fillna(False))
```

The engine handles sessions, force-exit, fees, sizing, and metrics. Return a
`Signals(long_entry, long_exit, short_entry=None, short_exit=None)` — the short
side is optional.

## Layout

- `backtest_lab/` — the reusable core: `data`, `sessions`, `metrics`,
  `strategy` (interface + registry), `engine`, `strategies/`, `report/`, and the
  `bt` CLI.
- `configs/` — example YAML presets.
- `docs/` — the generated GitHub Pages site (leaderboard + per-strategy pages).
- `tests/` — pytest suite (run `pytest -q`).
- `experiments/` — the original exploratory scripts. Archived and unsupported;
  kept for reference and as the parity baseline for the refactor.

## Studies & roadmap

Beyond the tradeable signal strategies, the lab includes broader **studies**
(DCA vs lump-sum by IRR, 2024-drawdown behavior, momentum/trend-template
screening, sector breakdowns) — showcased on the [studies page](docs/studies.html)
and archived in `experiments/`. Planned engine work (continuous/daily mode +
classic daily baselines, per-session futures tickers, parameter sweeps) is in
[ROADMAP.md](ROADMAP.md).

## Notes

- Data is parquet-cached under `cache/` after first download. Intraday (5m)
  history from yfinance only covers roughly the trailing 60 days.
- Defaults: fees 0.05% per leg, capital $10,000.
- The dashboard builds from bundled sample data by default (deterministic,
  offline); `bt build-site --live` refetches fresh data.
