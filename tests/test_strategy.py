import pandas as pd

from backtest_lab import strategy as st


def test_register_get_names():
    @st.register
    class Dummy(st.Strategy):
        name = "dummy_test"
        defaults = {"a": 1}

        def signals(self, df, params):
            return st.Signals(df["Close"] > 0, df["Close"] < 0)

    assert "dummy_test" in st.names()
    assert st.get("dummy_test") is Dummy
    assert Dummy.defaults == {"a": 1}


def test_signals_dataclass_defaults():
    le = pd.Series([True, False])
    lx = pd.Series([False, True])
    sig = st.Signals(le, lx)
    assert sig.short_entry is None
    assert sig.short_exit is None
    assert sig.long_entry.tolist() == [True, False]


def test_load_from_file(tmp_path):
    p = tmp_path / "mine.py"
    p.write_text(
        "from backtest_lab.strategy import Strategy, Signals\n"
        "class Mine(Strategy):\n"
        "    name = 'mine'\n"
        "    defaults = {}\n"
        "    def signals(self, df, params):\n"
        "        return Signals(df['Close'] > 0, df['Close'] < 0)\n"
    )
    cls = st.load_from_file(f"{p}:Mine")
    assert cls.name == "mine"
    assert issubclass(cls, st.Strategy)
