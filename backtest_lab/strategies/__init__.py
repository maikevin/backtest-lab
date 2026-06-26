"""Built-in strategies. Importing a strategy module registers it.

Each strategy module calls ``@register`` on its Strategy subclass, so importing
them here populates the registry on ``import backtest_lab.strategies``.
Strategy imports are added below as they are ported.
"""

from . import bbands  # noqa: F401  (registers bbands_long/short/bidir)
from . import foundations  # noqa: F401  (registers sma_cross/rsi_meanrev/bb_breakout/buy_hold)
from . import macd  # noqa: F401  (registers "macd")
from . import rsi_vwap  # noqa: F401  (registers "rsi_vwap")
from . import supertrend  # noqa: F401  (registers "supertrend")
from . import vwap  # noqa: F401  (registers "vwap")
