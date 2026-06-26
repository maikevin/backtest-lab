"""HTML templates for the generated site: landing dashboard + per-strategy page.

Each page links the shared ``assets/theme.css`` and carries the disclaimer.
"""
from .charts import equity_curve_svg, leaderboard_svg
from .theme import pct, verdict_class

DISCLAIMER = "Educational use only — not financial advice. Past results do not predict the future."


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _page(title, css_href, body):
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{_esc(title)}</title>'
            f'<link rel="stylesheet" href="{css_href}"></head><body><div class="wrap">'
            f'{body}</div></body></html>')


def _card(value, label, cls=""):
    return f'<div class="card"><div class="n {cls}">{value}</div><div class="l">{label}</div></div>'


def render_strategy_page(name, result, meta, css_href="../assets/theme.css"):
    s = result.stats
    rule = meta.get("rule", "")
    vclass = verdict_class(result.verdict)
    rets = result.trades["ret"].tolist() if len(result.trades) else []

    cards = "".join([
        _card(s["n_trades"], "trades"),
        _card(f'{s["win_rate"] * 100:.0f}%', "win rate"),
        _card(pct(s["total_ret"]), "total return",
              "green" if s["total_ret"] >= 0 else "red"),
        _card(f'{s["sharpe"]:.2f}', "sharpe"),
        _card(pct(-s["max_drawdown"] / max(meta.get("capital", 10000), 1)), "max drawdown", "red"),
        _card(result.verdict, "vs buy &amp; hold", "green" if result.verdict == "Beats" else "red"),
    ])

    rows = []
    for _, t in result.trades.iterrows():
        rc = "green" if t["ret"] >= 0 else "red"
        rows.append(
            f'<tr><td>{t["direction"]}</td><td class="muted">{t["entry_time"][:16]}</td>'
            f'<td class="muted">{t["exit_time"][:16]}</td>'
            f'<td class="mono">{t["entry_price"]:.2f}</td><td class="mono">{t["exit_price"]:.2f}</td>'
            f'<td class="mono {rc}">{pct(t["ret"])}</td><td class="muted">{t["reason"]}</td></tr>')
    trades_table = (
        '<table><tr><th>dir</th><th>entry</th><th>exit</th><th class="mono">in</th>'
        '<th class="mono">out</th><th class="mono">ret</th><th>reason</th></tr>'
        + ("".join(rows) if rows else '<tr><td colspan="7" class="muted">no trades</td></tr>')
        + "</table>")

    body = (
        f'<p class="eyebrow"><a href="../index.html">&larr; backtest-lab</a></p>'
        f'<h1>{_esc(name)}</h1>'
        f'<div class="sub">{_esc(rule)}</div>'
        f'<div class="sub">{_esc(meta.get("source_label", ""))}</div>'
        f'<div class="cards">{cards}</div>'
        f'<h2>Equity curve (cumulative per-trade return)</h2>'
        f'<div class="panel">{equity_curve_svg(rets)}</div>'
        f'<p class="muted">Buy &amp; hold over the same window: '
        f'<b class="green">{pct(result.bh["ret"])}</b> &rarr; '
        f'<span class="tag {vclass}">{result.verdict} buy &amp; hold</span></p>'
        f'<h2>Trades</h2>{trades_table}'
        f'<div class="disclaimer">{DISCLAIMER}</div>')
    return _page(f"{name} · backtest-lab", css_href, body)


def render_studies(studies, css_href="assets/theme.css"):
    """studies: list of dict(title, question, method, source)."""
    cards = []
    for s in studies:
        cards.append(
            f'<div class="panel"><h2 style="border:0;margin:0 0 6px;padding:0">{_esc(s["title"])}</h2>'
            f'<p><b>Question:</b> {_esc(s["question"])}</p>'
            f'<p class="muted"><b>Method:</b> {_esc(s["method"])}</p>'
            f'<p class="muted">Source: <code>{_esc(s["source"])}</code> (in the repo\'s '
            f'<code>experiments/</code> archive)</p></div>')
    body = (
        '<p class="eyebrow"><a href="index.html">&larr; backtest-lab</a></p>'
        '<h1>Studies</h1>'
        '<p class="muted">Beyond the tradeable signal strategies, the lab includes broader, '
        'showcase-only analyses. These are exploratory and not run through the CLI engine.</p>'
        + "".join(cards)
        + f'<div class="disclaimer">{DISCLAIMER}</div>')
    return _page("backtest-lab — studies", css_href, body)


def _leaderboard_section(title, source_label, rows):
    """One leaderboard: SVG bar chart + ranked table, scored vs buy & hold."""
    ranked = sorted(rows, key=lambda r: r["stats"]["total_ret"], reverse=True)
    bh_ret = ranked[0]["bh"]["ret"] if ranked else 0.0

    items = [("buy & hold", bh_ret * 100)] + [
        (r["name"], r["stats"]["total_ret"] * 100) for r in ranked]
    chart = leaderboard_svg(items)

    trows = [
        f'<tr><td class="muted">&mdash;</td><td class="green">buy &amp; hold</td>'
        f'<td class="mono">&mdash;</td><td class="mono">&mdash;</td>'
        f'<td class="mono green">{pct(bh_ret)}</td><td>&mdash;</td></tr>']
    for i, r in enumerate(ranked, 1):
        s = r["stats"]
        rc = "green" if s["total_ret"] >= 0 else "red"
        vclass = verdict_class(r["verdict"])
        trows.append(
            f'<tr><td class="mono">{i}</td>'
            f'<td><a href="strategies/{_esc(r["name"])}.html">{_esc(r["name"])}</a></td>'
            f'<td class="mono">{s["n_trades"]}</td><td class="mono">{s["win_rate"] * 100:.0f}%</td>'
            f'<td class="mono {rc}">{pct(s["total_ret"])}</td>'
            f'<td><span class="tag {vclass}">{r["verdict"]}</span></td></tr>')

    return (
        f'<h2>{_esc(title)}</h2>'
        + (f'<div class="sub">{_esc(source_label)}</div>' if source_label else "")
        + f'<div class="panel">{chart}</div>'
        '<table><tr><th>#</th><th>strategy</th><th class="mono">trades</th>'
        '<th class="mono">win</th><th class="mono">return</th><th>verdict</th></tr>'
        + "".join(trows) + "</table>")


def _studies_link(has_studies):
    return ('<p>Beyond the tradeable strategies, the lab includes broader '
            '<a href="studies.html">studies &rarr;</a></p>' if has_studies else "")


def render_index(rows, source_label="", css_href="assets/theme.css", has_studies=False):
    """Single-group dashboard. rows: list of dict(name, stats, bh, verdict)."""
    body = (
        '<p class="eyebrow">backtest-lab</p>'
        '<h1>Do popular trading strategies beat just holding?</h1>'
        '<p class="muted">Each strategy is backtested through the same engine and scored honestly '
        'against a buy &amp; hold baseline over the same window.</p>'
        + _leaderboard_section("Leaderboard", source_label, rows)
        + _studies_link(has_studies)
        + f'<div class="disclaimer">{DISCLAIMER}</div>')
    return _page("backtest-lab — strategy leaderboard", css_href, body)


def render_dashboard(groups, css_href="assets/theme.css", has_studies=False):
    """Multi-group dashboard. groups: list of dict(title, source_label, rows)."""
    body = (
        '<p class="eyebrow">backtest-lab</p>'
        '<h1>Do popular trading strategies beat just holding?</h1>'
        '<p class="muted">Every strategy runs through the same engine and is scored honestly against a '
        'buy &amp; hold baseline over the same window — intraday and daily, net of fees.</p>'
        + "".join(_leaderboard_section(g["title"], g["source_label"], g["rows"]) for g in groups)
        + _studies_link(has_studies)
        + f'<div class="disclaimer">{DISCLAIMER}</div>')
    return _page("backtest-lab — strategy leaderboard", css_href, body)
