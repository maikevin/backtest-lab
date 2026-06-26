"""Shared dark theme (one stylesheet across all generated pages) + helpers."""

THEME_CSS = """\
:root{--bg:#0f1117;--panel:#171a23;--panel2:#1d2130;--ink:#e7eaf0;--muted:#9aa3b2;
--line:#2a2f3d;--accent:#4ade80;--accent2:#60a5fa;--red:#f87171;
--mono:ui-monospace,"SF Mono",Menlo,monospace;
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;}
*{box-sizing:border-box;}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.6;}
.wrap{max-width:940px;margin:0 auto;padding:44px 28px 90px;}
a{color:var(--accent2);text-decoration:none;} a:hover{text-decoration:underline;}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin:0 0 8px;}
h1{font-size:28px;margin:0 0 8px;} h2{font-size:18px;margin:34px 0 12px;padding-top:12px;border-top:1px solid var(--line);}
.sub{color:var(--muted);font-family:var(--mono);font-size:13px;margin-bottom:6px;}
.cards{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:16px 0;}
@media(max-width:760px){.cards{grid-template-columns:repeat(3,1fr);}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:12px;text-align:center;}
.card .n{font-size:20px;font-weight:800;font-family:var(--mono);} .card .l{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-top:3px;}
.green{color:var(--accent);} .blue{color:var(--accent2);} .red{color:var(--red);} .muted{color:var(--muted);}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 18px;margin:14px 0;}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0;}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);}
th{color:var(--muted);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.04em;}
td.mono,th.mono{font-family:var(--mono);text-align:right;}
.tag{font-family:var(--mono);font-size:11px;padding:1px 8px;border-radius:5px;border:1px solid var(--line);}
.tag.beats{color:var(--accent);border-color:#2c5;} .tag.lags{color:var(--red);border-color:#622;}
.disclaimer{color:var(--muted);font-size:12px;font-family:var(--mono);margin-top:8px;}
footer{margin-top:46px;padding-top:16px;border-top:1px solid var(--line);font-size:12px;color:var(--muted);font-family:var(--mono);}
svg{max-width:100%;height:auto;display:block;}
"""


def pct(x, digits=2):
    """Format a fraction as a signed percent string."""
    return f"{x * 100:+.{digits}f}%"


def verdict_class(verdict):
    return "beats" if verdict == "Beats" else "lags"
