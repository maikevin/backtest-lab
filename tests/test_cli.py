import json

import backtest_lab.data as d
from backtest_lab.cli import main


def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("network hit — --sample should be offline")
    monkeypatch.setattr(d.yf, "download", _boom)


def test_cli_list(capsys):
    rc = main(["list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "rsi_vwap" in out


def test_cli_run_sample_offline(capsys, monkeypatch):
    _no_network(monkeypatch)
    rc = main(["run", "--strategy", "rsi_vwap", "--sample", "--sessions", "day"])
    out = capsys.readouterr().out
    assert rc == 0
    assert ("Beats" in out) or ("Lags" in out)
    assert "rsi_vwap" in out


def test_cli_run_continuous_sample_offline(capsys, monkeypatch):
    _no_network(monkeypatch)
    rc = main(["run", "--strategy", "sma_cross", "--sample"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sma_cross" in out
    assert "daily" in out                         # loaded the daily sample
    assert ("Beats" in out) or ("Lags" in out)


def test_cli_run_writes_json(capsys, monkeypatch, tmp_path):
    _no_network(monkeypatch)
    out_path = tmp_path / "result.json"
    rc = main(["run", "--strategy", "rsi_vwap", "--sample", "--sessions", "day",
               "--out", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload["strategy"] == "rsi_vwap"
    assert payload["stats"]["n_trades"] >= 0
    assert payload["verdict"] in ("Beats", "Lags")


def test_cli_strategy_file(capsys, monkeypatch, tmp_path):
    _no_network(monkeypatch)
    strat = tmp_path / "always.py"
    strat.write_text(
        "from backtest_lab.strategy import Strategy, Signals\n"
        "import pandas as pd\n"
        "class Always(Strategy):\n"
        "    name = 'always'\n"
        "    defaults = {}\n"
        "    def signals(self, df, params, session=None):\n"
        "        idx = df.index\n"
        "        return Signals(pd.Series(True, index=idx), pd.Series(False, index=idx))\n"
    )
    rc = main(["run", "--strategy-file", f"{strat}:Always", "--sample",
               "--sessions", "day"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "always" in out
