"""Pieces of the web page that Streamlit has no widget for, as small HTML strings. style.css gives them their look."""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ID = r"(?:N\d+|Q:[a-z0-9_]+)"
GROUP = re.compile(rf"\s*[\[(]\s*({ID}(?:\s*(?:,|;|and)\s*{ID})*)\s*[\])]|({ID})")
esc = html.escape


def style(css: str) -> str:
    """The stylesheet with its font inside it, so the look never depends on how the server was started."""
    font = base64.b64encode((HERE / "static" / "schibsted.woff2").read_bytes()).decode()
    return ("<style>@font-face{font-family:Schibsted;font-weight:400 900;font-display:block;"
            f"src:url(data:font/woff2;base64,{font}) format('woff2')}}\n{css}</style>")


def cited(text, describe) -> str:
    """What a speaker said, with evidence IDs such as [Q:rsi_14, N3] turned into readable tags.
    describe(id) gives (short label, full text shown on hover)."""
    def tags(m: re.Match) -> str:
        ids = re.findall(ID, m.group(0))
        return " " + " ".join('<abbr class="cite" title="{1}">{0}</abbr>'.format(*(esc(str(x)) for x in describe(i))) for i in ids)
    out, end = "", 0
    for m in GROUP.finditer(str(text)):
        out += esc(str(text)[end: m.start()]) + tags(m)
        end = m.end()
    return out + esc(str(text)[end:])


def price_line(closes: dict) -> str:
    """A year of closing prices as one line, shaded underneath, ending in a dot."""
    values = list(closes.values())
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = (high - low) or 1
    points = [(i / (len(values) - 1) * 100, 100 - (v - low) / span * 100) for i, v in enumerate(values)]
    path = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    # st.html removes <svg>, so the line is a mask over the text colour
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100' preserveAspectRatio='none'>"
           f"<polygon fill='#000' fill-opacity='.1' points='0,100 {path} 100,100'/><polyline fill='none' stroke='#000' "
           f"stroke-width='3' stroke-linejoin='round' vector-effect='non-scaling-stroke' points='{path}'/></svg>")
    mask = "url(data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode() + ")"
    return (f'<div class="line"><div class="plot"><b style="-webkit-mask-image:{mask};mask-image:{mask}"></b><i style="top:{points[-1][1]:.2f}%"></i></div>'
            f'<p>Price since {esc(next(iter(closes))[:7])}. Low {low:,.2f}, high {high:,.2f}.</p></div>')


def news_rows(headlines: dict) -> str:
    """One row per story: how good or bad the model rated it, then the headline."""
    rows = []
    for key, h in headlines.items():
        score = h.get("sentiment")
        mood = "none" if score is None else "good" if score > 0.15 else "bad" if score < -0.15 else "flat"
        title = esc(h["title"])
        if str(h.get("link", "")).startswith("https://"):
            title = f'<a href="{esc(h["link"])}" target="_blank" rel="noopener noreferrer">{title}</a>'
        more = len(h.get("also", []))
        about = " · ".join(filter(None, [key, esc(h.get("source") or ""), f"{more} similar {'report' if more == 1 else 'reports'}" if more else "",
                                         f"{esc(h['relevance'])} relevance" if h.get("relevance") else ""]))
        rows.append(f'<li class="{mood}"><b>{"?" if score is None else f"{score:+.1f}"}</b><div><p>{title}</p><small>{about}</small></div></li>')
    return f'<ul class="news">{"".join(rows)}</ul>'
