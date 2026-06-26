"""Trading sessions: configurable windows for splitting a day of bars.

A :class:`Session` is a half-open window ``[start_min, end_min)`` in minutes
from local midnight, plus a ``force_exit_min`` cutoff (open positions are
closed at/after it) and an optional per-session ``ticker`` override (e.g. SPY
during the cash day, ES=F overnight). Built-in :data:`PRESETS` mirror the
original session backtests.
"""
from dataclasses import dataclass


@dataclass
class Session:
    name: str
    start_min: int          # minutes from local midnight, inclusive
    end_min: int            # minutes from local midnight, exclusive
    force_exit_min: int     # close any open position at/after this minute
    ticker: str | None = None


def minute_of_day(ts) -> int:
    """Minutes since local midnight for a tz-aware timestamp."""
    return ts.hour * 60 + ts.minute


def in_session(ts, s: Session) -> bool:
    """True if ``ts`` falls in the half-open window ``[start_min, end_min)``."""
    m = minute_of_day(ts)
    return s.start_min <= m < s.end_min


PRESETS: dict[str, Session] = {
    "day":       Session("day", 6 * 60, 13 * 60, 13 * 60 + 10, "SPY"),
    "evening":   Session("evening", 15 * 60, 24 * 60, 24 * 60 + 10, "ES=F"),
    "overnight": Session("overnight", 0, 6 * 60, 6 * 60 + 10, "ES=F"),
}
