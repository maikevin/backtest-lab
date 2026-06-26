"""Re-run the three Bollinger backtests with a news-entry blackout.

Blocks new entries during 05:29-05:40 AM PST (= 08:29-08:40 AM ET), the
classic US economic data release window (NFP, CPI, PPI, jobless claims, etc.).
Existing positions can still exit inside the blackout.
"""
import os

import bbands_session_backtest as bb_long
import bbands_short_session_backtest as bb_short
import bbands_bidir_session_backtest as bb_bidir

HERE = os.path.dirname(__file__)
EXPORTS = os.path.join(HERE, "exports")

# 05:29-05:40 AM PST
BLACKOUT = [(5 * 60 + 29, 5 * 60 + 40)]
SUFFIX = " · news blackout 05:29–05:40 AM PST"

VARIANTS = [
    (bb_long,  "bbands_nonews_session_report.html"),
    (bb_short, "bbands_short_nonews_session_report.html"),
    (bb_bidir, "bbands_bidir_nonews_session_report.html"),
]

for mod, fname in VARIANTS:
    mod.BLACKOUT = BLACKOUT
    mod.TITLE_SUFFIX = SUFFIX
    mod.OUT_HTML = os.path.join(EXPORTS, fname)
    print(f"\n=== {fname} ===")
    mod.run()
