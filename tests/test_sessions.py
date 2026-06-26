import pandas as pd

from backtest_lab.sessions import PRESETS, Session, in_session, minute_of_day


def _t(h, m):
    return pd.Timestamp(f"2026-06-01 {h:02d}:{m:02d}", tz="America/Los_Angeles")


def test_minute_of_day():
    assert minute_of_day(_t(0, 0)) == 0
    assert minute_of_day(_t(6, 30)) == 390


def test_in_session_halfopen():
    s = Session("day", 6 * 60, 13 * 60, 13 * 60 + 10, "SPY")
    assert in_session(_t(6, 0), s)
    assert in_session(_t(12, 59), s)
    assert not in_session(_t(13, 0), s)
    assert not in_session(_t(5, 59), s)


def test_presets_match_original():
    assert PRESETS["day"].ticker == "SPY"
    assert PRESETS["evening"].ticker == "ES=F"
    assert PRESETS["overnight"].ticker == "ES=F"
    assert PRESETS["day"].start_min == 6 * 60
    assert PRESETS["day"].end_min == 13 * 60
    assert PRESETS["day"].force_exit_min == 13 * 60 + 10
    assert PRESETS["evening"].force_exit_min == 24 * 60 + 10
    assert PRESETS["overnight"].start_min == 0
    assert PRESETS["overnight"].force_exit_min == 6 * 60 + 10
