"""How the page looks: the styles, and the small tables that Streamlit has no plain version of."""
from __future__ import annotations

import html
import math
import re
import urllib.parse

from .answering import Result
from .config import PolicyDoc
from .retrieval import Hit


def mark_citations(result: Result) -> str:
    """The answer with each [1] in the accent colour, so the sources are easy to spot."""
    def mark(match: re.Match) -> str:
        return rf":primary[**\[{match[1]}\]**]" if 1 <= int(match[1]) <= len(result.sources) else match[0]

    return re.sub(r"\[(\d+)\]", mark, result.answer)


def first_citation(result: Result) -> int:
    """The number of the source cited first in the answer, which carries the main rule."""
    cited = [n for n, hit in enumerate(result.sources, 1) if hit in result.cited]
    return next((n for n in map(int, re.findall(r"\[(\d+)\]", result.answer)) if n in cited), cited[0])


def table(headings: list[str], rows: list[list[str]], kind: str = "") -> str:
    cells = lambda tag, row: "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in row)  # noqa: E731
    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f'<div class="{kind}"><table class="plain"><thead><tr>{cells("th", headings)}</tr></thead><tbody>{body}</tbody></table></div>'


def hit_table(hits: list[Hit], label) -> str:
    return table(["Score", "Paragraph found"], [[f"{h.score:.2f}", label(h)] for h in hits], "hits")


def document_table(docs: list[PolicyDoc]) -> str:
    return table(["Policy", "Reference", "Issued"], [[d.title, d.reference or "Not found", d.issued or "Not found"] for d in docs])


def logo() -> str:
    """A round mark of interlaced rings, like the engraving on a banknote, as a CSS image."""
    lines = []
    for radius, swing, waves, copies in [(150, 36, 12, 3), (78, 30, 8, 3)]:
        points = []
        for i in range(145):
            a = 2 * math.pi * i / 144
            r = radius + swing * math.sin(waves * a)
            points.append(f"{200 + r * math.cos(a):.0f},{200 + r * math.sin(a):.0f}")
        shape = " ".join(points)
        lines += [f'<polyline points="{shape}" transform="rotate({k * 360 / waves / copies:.1f} 200 200)"/>' for k in range(copies)]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400"><circle cx="200" cy="200" r="200" fill="#fff"/>'
        f'<g fill="none" stroke="#0F7B5F" stroke-width="5">{"".join(lines)}</g></svg>'
    )
    return f"url(\"data:image/svg+xml,{urllib.parse.quote(svg)}\")"


STYLES = """<style>
[data-testid="stHeader"],[data-testid="stSidebarHeader"]{background:#0F7B5F;height:3.75rem;min-height:3.75rem;color:#fff;}
[data-testid="stHeader"] button,[data-testid="stHeader"] svg,[data-testid="stSidebarHeader"] button{color:#fff;fill:#fff;}
[data-testid="stSidebarHeader"]{position:sticky;top:0;z-index:2;margin-bottom:1rem;padding:0;box-shadow:-2rem 0 #0F7B5F,2rem 0 #0F7B5F;}
[data-testid="stSidebarHeader"]::before{content:"BNM Compliance Assistant";font-weight:700;font-size:1rem;white-space:nowrap;
  padding-left:2.8rem;line-height:2.4rem;background:LOGO left center/2.4rem no-repeat;}
[data-testid="stSidebarHeader"] span,[data-testid="stHeader"] span{color:#fff!important;}
[data-testid="stSidebar"]{background:linear-gradient(#0F7B5F 3.75rem,#fff 3.75rem);border-right-color:transparent;}
[data-testid="stSidebarContent"]{background:none;scrollbar-width:thin;}
[data-testid="stMainBlockContainer"]{max-width:1360px;padding-top:4.9rem;}
[data-testid="stBottomBlockContainer"]{max-width:1360px;padding-top:.5rem;padding-bottom:1.25rem;}

[data-testid="stSidebar"] [class*="st-key-doc-"]{border-top:1px solid #DDE9E2;padding:.15rem 0;}
[class*="st-key-doc-"] [data-testid="stHorizontalBlock"]{flex-wrap:nowrap;}
[class*="st-key-doc-"] [data-testid="stColumn"]{min-width:0;}
[class*="st-key-doc-"] [data-testid="stColumn"]:last-child{flex:0 0 2.2rem;}
[class*="st-key-doc-"] label p{white-space:normal!important;line-height:1.35;}

.plain{width:100%;border-collapse:collapse;font-size:.93rem;font-variant-numeric:tabular-nums;}
.plain th{text-align:left;font-weight:600;padding:.4rem .9rem .4rem 0;border-bottom:1px solid #1C2321;}
.plain td{padding:.45rem .9rem .45rem 0;border-bottom:1px solid #DDE9E2;vertical-align:top;}

.plain td:nth-child(n+2):not(:only-child){white-space:nowrap;}
.hits .plain td{white-space:normal;}

[data-testid="stButtonGroup"] button{border:0;border-bottom:3px solid transparent;border-radius:0!important;background:none!important;padding:0 .1rem;margin-right:1.5rem;font-weight:600;}
[data-testid="stButtonGroup"] button[aria-checked="true"]{border-bottom-color:#0F7B5F;}
[data-testid="stChatInput"]>div{background:#fff;border-color:#8A9490;}

[class*="st-key-panel-"]{background:#fff;}

.st-key-panel-examples button{justify-content:flex-start;text-align:left;padding:.45rem 0;min-height:0;border-radius:0;border-top:1px solid #DDE9E2;}
.st-key-panel-examples button>div{width:100%;justify-content:flex-start;}
.st-key-panel-examples button p{white-space:normal;text-align:left;color:#0F7B5F;}
.st-key-panel-examples button:hover p{text-decoration:underline;}

[class*="st-key-ask-"]{background:#DDF0E7;border-radius:9px;padding:.8rem 1.1rem;margin-top:.5rem;}
[class*="st-key-ask-"] p{font-weight:600;font-size:1.15rem;line-height:1.4;}

@media (max-width:767px){
  [data-testid="stHeader"]::after{content:"BNM Compliance Assistant";position:absolute;left:3.5rem;top:.85rem;font-weight:700;
    padding-left:2.6rem;line-height:2.1rem;background:LOGO left center/2.1rem no-repeat;}
  .plain{font-size:.86rem;}
  .plain td:nth-child(n+2):not(:only-child){white-space:normal;}
}
</style>""".replace("LOGO", logo())
