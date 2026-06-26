"""Command-line interface: ``bt list`` and ``bt run``.

Custom runs come from CLI flags, an optional YAML config, or both (CLI flags
override YAML, which overrides strategy defaults). ``--sample`` runs offline on
the bundled SPY 5m data; ``--strategy-file path.py:Class`` runs your own
strategy without packaging it.

Educational use only — not financial advice.
"""
import argparse
import json
import os

import pandas as pd
import yaml

from . import data, engine
from . import strategies as _strategies  # noqa: F401  (populates the registry)
from . import strategy as strategy_mod
from .sessions import PRESETS

_PKG = os.path.dirname(__file__)
SAMPLE_PARQUET = os.path.join(_PKG, "sample_data", "SPY_5m_sample.parquet")
SAMPLE_1D_PARQUET = os.path.join(_PKG, "sample_data", "SPY_1d_sample.parquet")


def _build_parser():
    p = argparse.ArgumentParser(prog="bt", description="backtest-lab CLI")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("list", help="list registered strategies")

    r = sub.add_parser("run", help="run a backtest")
    r.add_argument("--strategy", help="registered strategy name")
    r.add_argument("--strategy-file", dest="strategy_file",
                   help="external strategy as path/to/file.py:ClassName")
    r.add_argument("--ticker")
    r.add_argument("--interval")
    r.add_argument("--days", type=int)
    r.add_argument("--start")
    r.add_argument("--end")
    r.add_argument("--sessions", help="comma-separated preset names, e.g. day,evening")
    r.add_argument("--fees", type=float)
    r.add_argument("--capital", type=float)
    r.add_argument("--config", help="YAML config file")
    r.add_argument("--sample", action="store_true",
                   help="use bundled sample data (offline)")
    r.add_argument("--out", help="write the result as JSON to this path")

    b = sub.add_parser("build-site", help="generate the docs/ site")
    b.add_argument("--out", default="docs", help="output directory (default: docs)")
    b.add_argument("--live", action="store_true",
                   help="fetch fresh data instead of the bundled sample")
    b.add_argument("--days", type=int, default=59)
    b.add_argument("--fees", type=float, default=0.0005)
    return p


def _merge(args, cfg):
    """CLI flag (if given) overrides YAML (if present) overrides default."""
    def pick(key, default):
        v = getattr(args, key, None)
        if v is not None:
            return v
        if key in cfg:
            return cfg[key]
        return default

    return {
        "ticker": pick("ticker", "SPY"),
        "interval": pick("interval", "5m"),
        "days": pick("days", 59),
        "start": pick("start", None),
        "end": pick("end", None),
        "fees": pick("fees", 0.0005),
        "capital": pick("capital", 10000),
        "params": cfg.get("params", {}),
    }


def _resolve_sessions(args, cfg):
    raw = args.sessions if args.sessions is not None else cfg.get("sessions", ["day"])
    names = raw.split(",") if isinstance(raw, str) else list(raw)
    return [PRESETS[n.strip()] for n in names], [n.strip() for n in names]


def _resolve_strategy(args, cfg):
    if args.strategy_file:
        return strategy_mod.load_from_file(args.strategy_file)
    name = args.strategy or cfg.get("strategy")
    if not name:
        raise SystemExit("error: provide --strategy or --strategy-file (or set it in --config)")
    return strategy_mod.get(name)


def _cmd_list():
    for name in strategy_mod.names():
        print(name)
    return 0


def _cmd_run(args):
    cfg = {}
    if args.config:
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}

    opts = _merge(args, cfg)
    strat_cls = _resolve_strategy(args, cfg)
    strat = strat_cls()
    continuous = getattr(strat, "mode", "session") == "continuous"

    if args.sample:
        df = pd.read_parquet(SAMPLE_1D_PARQUET if continuous else SAMPLE_PARQUET)
        source = "sample (daily)" if continuous else "sample"
    else:
        # continuous strategies default to daily bars unless overridden
        interval = opts["interval"]
        if continuous and args.interval is None and "interval" not in cfg:
            interval = "1d"
        df = data.load(opts["ticker"], interval=interval, days=opts["days"],
                       start=opts["start"], end=opts["end"])
        source = opts["ticker"]

    if continuous:
        session_names = ["continuous"]
        r = engine.run_continuous(strat, df, params=opts["params"],
                                  fees=opts["fees"], capital=opts["capital"])
    else:
        sessions, session_names = _resolve_sessions(args, cfg)
        r = engine.run(strat, df, sessions, params=opts["params"],
                       fees=opts["fees"], capital=opts["capital"])

    s = r.stats
    print(f"Strategy: {strat.name}   Source: {source}   "
          f"Sessions: {','.join(session_names)}")
    print(f"Trades: {s['n_trades']}   Win rate: {s['win_rate'] * 100:.1f}%   "
          f"Total return: {s['total_ret'] * 100:.2f}%   Sharpe: {s['sharpe']:.2f}")
    print(f"Buy & hold: {r.bh['ret'] * 100:.2f}%   ->  Verdict: "
          f"{r.verdict} buy & hold")
    print("Not financial advice — educational only.")

    if args.out:
        payload = {
            "strategy": strat.name,
            "source": source,
            "sessions": session_names,
            "stats": s,
            "bh": r.bh,
            "verdict": r.verdict,
            "trades": r.trades.to_dict(orient="records"),
        }
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Wrote {args.out}")
    return 0


def _cmd_build_site(args):
    from .report.build import build_site
    written = build_site(out_dir=args.out, fees=args.fees,
                         sample=not args.live, days=args.days)
    print(f"Wrote {len(written)} files to {args.out}/")
    print(f"Open {args.out}/index.html")
    return 0


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "run":
        return _cmd_run(args)
    if args.cmd == "build-site":
        return _cmd_build_site(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
