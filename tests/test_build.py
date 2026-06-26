from backtest_lab.report.build import build_site
from backtest_lab.strategy import names


def test_build_site_creates_pages(tmp_path):
    written = build_site(out_dir=str(tmp_path))
    assert len(written) >= 1 + 2 + len(names())   # theme + svg + index + per-strategy

    index = tmp_path / "index.html"
    assert index.exists()
    assert (tmp_path / "assets" / "theme.css").exists()
    assert (tmp_path / "assets" / "leaderboard.svg").exists()

    html = index.read_text()
    for n in names():
        assert (tmp_path / "strategies" / f"{n}.html").exists()
        assert f"strategies/{n}.html" in html

    # studies showcase is generated and linked from the index
    assert (tmp_path / "studies.html").exists()
    assert "studies.html" in html

    # the index is lean, not a multi-MB embedded-data dump
    assert index.stat().st_size < 100_000


def test_build_site_pages_have_disclaimer(tmp_path):
    build_site(out_dir=str(tmp_path))
    page = (tmp_path / "strategies" / "rsi_vwap.html").read_text()
    assert "not financial advice" in page.lower()
    assert "<svg" in page
