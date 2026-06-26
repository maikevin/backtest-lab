"""Strategy interface, signal container, and a name registry.

A strategy declares only its rules: given a bar DataFrame and a params dict, it
returns entry/exit :class:`Signals`. The engine owns everything generic
(sessions, sizing, fees, force-exit, metrics), so strategies stay tiny.

Register built-ins with the :func:`register` decorator; load an external
strategy file at runtime with :func:`load_from_file`.
"""
import importlib.util
from dataclasses import dataclass

import pandas as pd


@dataclass
class Signals:
    """Boolean Series (aligned to the bar index) marking entries and exits.

    The short side is optional; long-only strategies leave it ``None``.
    """
    long_entry: pd.Series
    long_exit: pd.Series
    short_entry: pd.Series | None = None
    short_exit: pd.Series | None = None


class Strategy:
    """Base class for all strategies.

    Subclasses set ``name`` and ``defaults`` and implement :meth:`signals`.
    """
    name: str = "base"
    defaults: dict = {}
    # "session" = intraday, split by trading sessions with force-exit;
    # "continuous" = hold across bars, no session/force-exit (e.g. daily strategies).
    mode: str = "session"

    def signals(self, df: pd.DataFrame, params: dict, session=None) -> Signals:
        """Return entry/exit signals for ``df``.

        ``session`` (a :class:`~backtest_lab.sessions.Session` or ``None``) is
        passed by the engine for strategies whose indicators are session-scoped
        (e.g. a per-session VWAP). Most strategies can ignore it.
        """
        raise NotImplementedError


_REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    """Class decorator that adds a strategy to the registry under its ``name``."""
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> type[Strategy]:
    """Look up a registered strategy class by name."""
    return _REGISTRY[name]


def names() -> list[str]:
    """Sorted list of registered strategy names."""
    return sorted(_REGISTRY)


def load_from_file(spec: str) -> type[Strategy]:
    """Load a Strategy subclass from ``"path/to/file.py:ClassName"``."""
    path, cls_name = spec.rsplit(":", 1)
    mod_spec = importlib.util.spec_from_file_location("user_strategy", path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"could not load strategy file: {path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return getattr(module, cls_name)
