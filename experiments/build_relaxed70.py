"""Rerun the relaxed RSI+VWAP backtest with exit target raised from 60 to 70.

Keeps everything else identical (40 entry zone, 5-bar lookback, VWAP stop).
Tests whether holding for full overbought (RSI>70) beats quick mean-reversion
exit (RSI>60).
"""
import os

import rsi_vwap_relaxed_session_backtest as m

m.EXIT_LEVEL = 70
m.OUT_HTML = os.path.join(m.EXPORTS, "rsi_vwap_relaxed70_session_report.html")
m.TITLE_SUFFIX = " · exit raised to RSI&gt;70"

m.run()
