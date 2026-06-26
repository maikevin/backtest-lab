from backtest_lab.report.charts import equity_curve_svg, leaderboard_svg


def test_equity_curve_basic():
    svg = equity_curve_svg([0.01, -0.02, 0.03])
    assert svg.startswith("<svg")
    assert "<polyline" in svg


def test_equity_curve_empty_no_crash():
    svg = equity_curve_svg([])
    assert svg.startswith("<svg")
    assert "no trades" in svg


def test_equity_curve_single_trade():
    svg = equity_curve_svg([0.05])      # cum = [0, 0.05], two points
    assert "<polyline" in svg


def test_leaderboard_basic():
    svg = leaderboard_svg([("vwap", 2.23), ("bbands_short", -1.31)])
    assert svg.startswith("<svg")
    assert "<rect" in svg
    assert "vwap" in svg and "bbands_short" in svg


def test_leaderboard_empty_and_zero():
    assert leaderboard_svg([]).startswith("<svg")
    # all-zero must not divide by zero
    svg = leaderboard_svg([("a", 0.0)])
    assert svg.startswith("<svg")
