# Roadmap

backtest-lab today is a reusable core (data, sessions, metrics, strategy
interface, engine), a `bt` CLI, seven intraday session strategies (all parity-
checked against their originals), and a generated dashboard. Planned next:

## Shipped
- ~~**Continuous (non-session) mode + daily foundations**~~ — done. A
  `run_continuous` path holds across bars with no session/force-exit, plus daily
  baselines (`sma_cross`, `rsi_meanrev`, `bb_breakout`, `buy_hold`) on a bundled
  daily SPY sample. The dashboard now shows an intraday and a daily leaderboard.

## Engine
- **Per-session tickers.** Run a strategy across sessions on different
  instruments (e.g. SPY during the cash day, ES=F overnight) in one go, with a
  well-defined blended buy & hold baseline.

## Strategies & analysis
- Parameter sweeps (`bt sweep`) over a strategy's params with a results grid.
- More strategies (Keltner, Donchian, ORB, RSI-2).
- Cross-sectional studies promoted from `experiments/` into a supported form
  (DCA/IRR, momentum/trend-template, sector breakdown).

## Site & distribution
- `bt build-site --live` scheduled refreshes.
- Publish to PyPI once the API stabilizes.
- Optional interactive charts (currently inline SVG for leanness).

## Notes
- All results are reported net of fees and next to a buy & hold baseline.
- Educational use only — not financial advice.
