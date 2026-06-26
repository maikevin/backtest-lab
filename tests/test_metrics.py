import pandas as pd

from backtest_lab.metrics import buy_and_hold, trade_stats, verdict


def test_trade_stats_known():
    trades = pd.DataFrame({
        "entry_price": [100, 100, 100, 100],
        "exit_price": [110, 90, 105, 100],
        "pnl": [10, -10, 5, 0],
        "ret": [0.10, -0.10, 0.05, 0.0],
    })
    s = trade_stats(trades)
    assert s["n_trades"] == 4
    assert abs(s["win_rate"] - 0.5) < 1e-9          # 2 of 4 pnl > 0
    assert abs(s["total_pnl"] - 5) < 1e-9
    assert abs(s["avg_ret"] - 0.0125) < 1e-9


def test_trade_stats_empty():
    empty = pd.DataFrame(columns=["entry_price", "exit_price", "pnl", "ret"])
    s = trade_stats(empty)
    assert s["n_trades"] == 0
    assert s["win_rate"] == 0.0
    assert s["total_pnl"] == 0.0
    assert s["sharpe"] == 0.0
    assert s["max_drawdown"] == 0.0


def test_max_drawdown_on_equity_curve():
    # cumulative pnl: 10, 0, 5, 5 -> peak 10, trough after = 0 -> drawdown 10
    trades = pd.DataFrame({
        "entry_price": [1, 1, 1, 1], "exit_price": [1, 1, 1, 1],
        "pnl": [10, -10, 5, 0], "ret": [0, 0, 0, 0],
    })
    s = trade_stats(trades)
    assert abs(s["max_drawdown"] - 10) < 1e-9


def test_buy_and_hold_and_verdict():
    df = pd.DataFrame({"Close": [100, 120]})
    bh = buy_and_hold(df, capital=10000)
    assert abs(bh["ret"] - 0.20) < 1e-9
    assert abs(bh["pnl"] - 2000) < 1e-9
    assert verdict(0.25, 0.20) == "Beats"
    assert verdict(0.10, 0.20) == "Lags"
