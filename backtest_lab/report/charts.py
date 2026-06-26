"""Inline-SVG charts, generated in pure Python.

No JavaScript and no embedded datasets — equity curves plot the per-trade
cumulative return (a handful of points) and the leaderboard is a small bar
chart, so rendered pages stay a few KB.
"""
BLUE = "#60a5fa"
GREEN = "#4ade80"
RED = "#f87171"
MUTED = "#9aa3b2"
LINE = "#2a2f3d"


def equity_curve_svg(rets, width=720, height=220, pad=28):
    """Cumulative per-trade return as a polyline (start at 0)."""
    rets = list(rets)
    if len(rets) == 0:
        return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
                f'role="img" aria-label="equity curve">'
                f'<text x="{width / 2}" y="{height / 2}" fill="{MUTED}" '
                f'font-family="monospace" font-size="13" text-anchor="middle">no trades</text></svg>')

    cum = [0.0]
    for r in rets:
        cum.append(cum[-1] + r)
    n = len(cum)

    lo, hi = min(cum), max(cum)
    span = (hi - lo) or 1.0
    iw = width - 2 * pad
    ih = height - 2 * pad

    def x(i):
        return pad + (iw * i / (n - 1) if n > 1 else iw / 2)

    def y(v):
        return pad + ih * (1 - (v - lo) / span)

    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(cum))
    color = GREEN if cum[-1] >= 0 else RED
    zero_y = y(0.0) if lo <= 0 <= hi else None
    zero_line = (f'<line x1="{pad}" y1="{zero_y:.1f}" x2="{width - pad}" y2="{zero_y:.1f}" '
                 f'stroke="{LINE}" stroke-dasharray="3 3"/>') if zero_y is not None else ""

    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="equity curve">'
            f'{zero_line}'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round"/></svg>')


def leaderboard_svg(items, width=720, row_h=34, pad=10, label_w=140, val_w=72):
    """Zero-centered horizontal bars. items = [(label, value)] (value in %)."""
    items = list(items)
    if not items:
        return (f'<svg viewBox="0 0 {width} 40" xmlns="http://www.w3.org/2000/svg">'
                f'<text x="{width / 2}" y="24" fill="{MUTED}" font-family="monospace" '
                f'font-size="13" text-anchor="middle">no data</text></svg>')

    height = row_h * len(items) + pad * 2
    plot_w = width - label_w - val_w - pad * 2
    half = plot_w / 2
    x0 = label_w + pad + half  # zero axis
    maxabs = max((abs(v) for _, v in items), default=1.0) or 1.0

    parts = [f'<line x1="{x0:.1f}" y1="{pad}" x2="{x0:.1f}" y2="{height - pad}" stroke="{LINE}"/>']
    for i, (label, v) in enumerate(items):
        cy = pad + i * row_h
        bw = abs(v) / maxabs * half
        if v >= 0:
            bx, color = x0, BLUE
        else:
            bx, color = x0 - bw, RED
        parts.append(
            f'<rect x="{bx:.1f}" y="{cy + 6:.1f}" width="{bw:.1f}" height="{row_h - 14}" '
            f'rx="3" fill="{color}"/>'
            f'<text x="{pad}" y="{cy + row_h / 2 + 4:.1f}" fill="#e7eaf0" '
            f'font-family="monospace" font-size="12.5">{_esc(label)}</text>'
            f'<text x="{width - pad}" y="{cy + row_h / 2 + 4:.1f}" fill="{color}" '
            f'font-family="monospace" font-size="12.5" text-anchor="end">{v:+.2f}%</text>'
        )
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="leaderboard">' + "".join(parts) + "</svg>")


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
