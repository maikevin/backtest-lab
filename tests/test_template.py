import pandas as pd

from backtest_lab.engine import TRADE_COLUMNS, Result
from backtest_lab.report.template import (
    render_index, render_strategy_page, render_studies)


def _result(total_ret=0.05, verdict="Beats"):
    trades = pd.DataFrame([{
        "session": "day", "direction": "long",
        "entry_time": "2026-03-01T06:30:00", "exit_time": "2026-03-01T07:00:00",
        "entry_price": 100.0, "exit_price": 105.0, "pnl": 500.0, "ret": 0.05,
        "reason": "signal_exit",
    }], columns=TRADE_COLUMNS)
    stats = {"n_trades": 1, "win_rate": 1.0, "total_ret": total_ret,
             "sharpe": 1.2, "max_drawdown": 0.0, "total_pnl": 500.0, "avg_ret": 0.05}
    bh = {"ret": 0.03, "pnl": 300.0}
    return Result(trades, stats, bh, verdict, {"day": []})


def test_render_strategy_page():
    html = render_strategy_page("rsi_vwap", _result(),
                                {"rule": "RSI pullback + VWAP", "capital": 10000})
    assert html.startswith("<!DOCTYPE html>")
    assert "rsi_vwap" in html
    assert "Beats" in html
    assert "not financial advice" in html.lower()
    assert "<svg" in html              # equity curve embedded


def test_render_index_lists_and_links():
    rows = [
        {"name": "vwap", "stats": _result(0.0223).stats, "bh": {"ret": 0.0331}, "verdict": "Lags"},
        {"name": "macd", "stats": _result(0.0202).stats, "bh": {"ret": 0.0331}, "verdict": "Lags"},
    ]
    html = render_index(rows, source_label="SPY 5m sample")
    assert "vwap" in html and "macd" in html
    assert 'href="strategies/vwap.html"' in html
    assert 'href="strategies/macd.html"' in html
    assert "buy &amp; hold" in html
    assert "not financial advice" in html.lower()


def test_render_index_studies_link():
    rows = [{"name": "vwap", "stats": _result().stats, "bh": {"ret": 0.03}, "verdict": "Lags"}]
    assert 'href="studies.html"' in render_index(rows, has_studies=True)
    assert 'href="studies.html"' not in render_index(rows, has_studies=False)


def test_render_studies():
    studies = [
        {"title": "DCA & dip-buying", "question": "Does DCA beat lump sum?",
         "method": "IRR comparison", "source": "dca_analysis.py"},
        {"title": "Sector breakdown", "question": "Which sectors?",
         "method": "yfinance sectors", "source": "sector_analysis.py"},
    ]
    html = render_studies(studies)
    assert "DCA &amp; dip-buying" in html
    assert "Sector breakdown" in html
    assert "dca_analysis.py" in html
    assert "not financial advice" in html.lower()
