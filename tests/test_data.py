import pandas as pd

import backtest_lab.data as d


def _fake_bars(tz="America/Los_Angeles"):
    idx = pd.date_range("2026-06-01", periods=3, freq="5min", tz=tz)
    return pd.DataFrame(
        {"Open": [1, 2, 3], "High": [1, 2, 3], "Low": [1, 2, 3],
         "Close": [1, 2, 3], "Volume": [10, 10, 10]},
        index=idx,
    )


def test_load_reads_cache_without_network(tmp_path, monkeypatch):
    df = _fake_bars()
    start = pd.Timestamp("2026-06-01")
    end = pd.Timestamp("2026-06-02")
    key = f"SPY_5m_{start.date()}_{end.date()}.parquet"
    df.to_parquet(tmp_path / key)

    def _boom(*a, **k):
        raise AssertionError("network hit — should have used cache")

    monkeypatch.setattr(d.yf, "download", _boom)

    out = d.load("SPY", interval="5m", start="2026-06-01", end="2026-06-02",
                 cache_dir=str(tmp_path))
    assert len(out) == 3
    assert str(out.index.tz) == "America/Los_Angeles"


def test_cache_key_replaces_equals_in_ticker(tmp_path, monkeypatch):
    # futures tickers like ES=F must produce a filesystem-safe cache key.
    df = _fake_bars()
    start = pd.Timestamp("2026-06-01")
    end = pd.Timestamp("2026-06-02")
    key = f"ES_F_5m_{start.date()}_{end.date()}.parquet"
    df.to_parquet(tmp_path / key)

    def _boom(*a, **k):
        raise AssertionError("network hit — should have used cache")

    monkeypatch.setattr(d.yf, "download", _boom)

    out = d.load("ES=F", interval="5m", start="2026-06-01", end="2026-06-02",
                 cache_dir=str(tmp_path))
    assert len(out) == 3
