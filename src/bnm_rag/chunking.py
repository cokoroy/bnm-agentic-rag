"""Turn a BNM policy PDF into citable chunks.

BNM policies are numbered ("S 10.10 A financial institution must ..."), so the
natural unit is the numbered paragraph, not a fixed window of characters. Each
chunk keeps its paragraph number, section, page and whether it is a Standard (S,
binding) or Guidance (G).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import pymupdf

from .config import PolicyDoc

HEADER_BOTTOM = 60  # header text sits above this y position on every page
FOOTER_TOP = 778
FOOTNOTE_SIZE = 10.5  # body text is 12 pt, footnotes are 10 pt or less
MAX_WORDS = 260

PARA = re.compile(r"^(?:([SG])\s*)?(\d{1,2})\.(\d{1,2})\.?(?:\s+|(?=[A-Z]))(\S.*)$")
PARA_ALONE = re.compile(r"^(?:([SG])\s*)?(\d{1,2})\.(\d{1,2})\.?$")
SECTION = re.compile(r"^(\d{1,2})\.?\s+([A-Za-z].*)$")
APPENDIX = re.compile(r"^(?:APPENDICES\s+)?(appendix|annex)\s+([0-9]{1,2}|[IVX]+)\b[\s:.\-–]*(.*)$", re.I)
PART = re.compile(r"^PART\s+[A-Z]\b", re.I)
PRACTICE = re.compile(r"^(good|poor) practices?\b", re.I)
PAGE_MARK = re.compile(r"\x01(\d+)\x02")
ITEM = re.compile(r"^(\((?:[a-z]{1,2}|[ivx]+)\)|\d{1,2}\.|[•\-])\s")


@dataclass
class Row:
    page: int
    x: float
    text: str
    bold: bool
    size: float


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    section: str
    para: str
    level: str  # "S", "G" or ""
    page: int
    page_end: int
    text: str

    @property
    def search_text(self) -> str:
        """What gets indexed: the paragraph plus where it sits in the document."""
        where = f"{self.doc_title} | {self.section}"
        return f"{where} | paragraph {self.para}\n{self.text}" if self.para else f"{where}\n{self.text}"

    @property
    def label(self) -> str:
        if self.para:
            return f"para {self.para}"
        return self.section or "front matter"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Open:
    section: str
    para: str
    level: str
    page: int = 0  # page of the last line added
    lines: list[tuple[str, str]] = field(default_factory=list)  # (text, page mark)


def extract_rows(path) -> list[Row]:
    """Read visual rows in reading order, joining pieces that share a baseline."""
    rows: list[Row] = []
    with pymupdf.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            pieces = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    # Small raised digits are footnote marks, which read as noise in text.
                    spans = [s for s in spans if not (s["size"] < 9 and s["text"].strip().isdigit())]
                    y = line["bbox"][1]
                    if not spans or y < HEADER_BOTTOM or y > FOOTER_TOP:
                        continue
                    text = " ".join("".join(s["text"] for s in spans).split())
                    main = max(spans, key=lambda s: len(s["text"]))
                    pieces.append((y, spans[0]["bbox"][0], text, bool(main["flags"] & 16), main["size"]))
            pieces.sort(key=lambda p: p[0])
            groups: list[list[tuple]] = []
            for piece in pieces:
                if groups and piece[0] - groups[-1][0][0] <= 4:
                    groups[-1].append(piece)
                else:
                    groups.append([piece])
            for group in groups:
                group.sort(key=lambda p: p[1])
                main = max(group, key=lambda p: len(p[2]))
                rows.append(Row(page_no, group[0][1], " ".join(p[2] for p in group), main[3], main[4]))
    return rows


def _is_contents_page(rows: list[Row]) -> bool:
    return sum("....." in r.text for r in rows) >= 3


def _next_in_sequence(sec: int, sub: int, current: tuple[int, int]) -> bool:
    """A real paragraph follows the last one. A wrapped cross-reference does not."""
    cur_sec, cur_sub = current
    if current == (0, 0):
        return True
    if sec == cur_sec:
        return cur_sub < sub <= cur_sub + 2
    return cur_sec < sec <= cur_sec + 2 and sub == 1


def chunk_rows(rows: list[Row], doc: PolicyDoc) -> list[Chunk]:
    done: list[_Open] = []
    section, sub, current = "", "", (0, 0)
    in_appendix = False
    open_: _Open | None = None
    footnotes: dict[int, list[str]] = {}

    def start(para: str, level: str, page: int) -> None:
        nonlocal open_
        if open_ and open_.lines:
            done.append(open_)
        open_ = _Open(f"{section} > {sub}" if sub else section, para, level)

    def add(text: str, page: int) -> None:
        mark = f"\x01{page}\x02" if open_.page != page else ""
        open_.page = page
        open_.lines.append((text, mark))

    def para_match(row: Row):
        m = PARA.match(row.text) or PARA_ALONE.match(row.text)
        ok = m and row.x < 105 and _next_in_sequence(int(m[2]), int(m[3]), current)
        return m if ok else None

    def section_match(row: Row):
        m = SECTION.match(row.text)
        ok = m and row.bold and row.x < 105 and (current[0] == 0 or current[0] < int(m[1]) <= current[0] + 2)
        return m if ok else None

    for i, r in enumerate(rows):
        text = r.text.strip()
        if not in_appendix and r.size <= FOOTNOTE_SIZE:
            footnotes.setdefault(r.page, []).append(text)
            continue
        if APPENDIX.match(text) and r.bold and r.x < 105 and not text.endswith("."):
            in_appendix, section, sub = True, text.removeprefix("APPENDICES "), ""
            start("", "", r.page)
            continue
        if not in_appendix:
            if PART.match(text) and r.bold:
                sub = ""
                start("", "", r.page)
                continue
            if m := para_match(r):
                current = (int(m[2]), int(m[3]))
                start(f"{m[2]}.{m[3]}", m[1] or "", r.page)
                if m.re is PARA:
                    add(m[4], r.page)
                continue
            if s := section_match(r):
                section, sub = f"{s[1]} {s[2]}", ""
                start("", "", r.page)
                continue
        if text in ("S", "G"):  # a margin mark whose paragraph is on the next row
            continue
        if r.bold and len(text) < 110 and not ITEM.match(text) and not PRACTICE.match(text):
            following = next((n for n in rows[i + 1 :] if n.text.strip() not in ("S", "G")), None)
            if in_appendix:  # keep small tables whole: only break once there is enough text
                if sum(len(t.split()) for t, _ in open_.lines) >= 80:
                    start("", "", r.page)
            elif text[0].isupper() and not text.endswith(".") and following and para_match(following):
                sub = text
                start("", "", r.page)
                continue
        if open_ is None:
            start("", "", r.page)
        add(text, r.page)
    if open_ and open_.lines:
        done.append(open_)
    for page, lines in footnotes.items():
        done.append(_Open(f"Page {page} > Footnotes", "", "", page, [(t, f"\x01{page}\x02" if n == 0 else "") for n, t in enumerate(lines)]))

    chunks: list[Chunk] = []
    for o in done:
        page = 0
        for part in split_long(_join(o.lines)):
            marks = [int(p) for p in PAGE_MARK.findall(part)]
            # A repeated lead-in brings its own page mark, so ignore marks already passed.
            marks = [p for p in marks if p >= page]
            starts_new_page = PAGE_MARK.match(part.split("\n", 1)[-1] if page else part)
            first = marks[0] if marks and (not page or starts_new_page) else page
            last = max([first, *marks])
            page = last
            clean = PAGE_MARK.sub("", part)
            if len(clean.split()) < 4:
                continue
            chunks.append(
                Chunk(
                    id=f"{doc.id}-{o.para or 'p' + str(first)}-{len(chunks)}",
                    doc_id=doc.id, doc_title=doc.title, section=o.section, para=o.para, level=o.level,
                    page=first, page_end=last, text=clean,
                )
            )
    return chunks


def _join(lines: list[tuple[str, str]]) -> str:
    """Undo line wrapping, keep list items on their own lines, mark page changes."""
    out = ""
    for line, mark in lines:
        out += ("\n" if out and ITEM.match(line) else " " if out else "") + mark + line
    return out


def split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split at list items, repeating the lead-in so every part makes sense alone."""
    if len(text.split()) <= max_words:
        return [text]
    lines: list[str] = []
    for line in text.split("\n"):
        if len(line.split()) <= max_words:
            lines.append(line)
            continue
        sentence_group = ""
        for sentence in re.split(r"(?<=[.;])\s+", line):
            if sentence_group and len((sentence_group + sentence).split()) > max_words * 0.7:
                lines.append(sentence_group.strip())
                sentence_group = ""
            sentence_group += sentence + " "
        lines.append(sentence_group.strip())
    lead = lines[0] if len(lines[0].split()) <= 60 and lines[0].rstrip().endswith((":", "-", "–")) else ""
    parts, buf = [], []
    for line in lines[1:] if lead else lines:
        if buf and len(" ".join([lead, *buf, line]).split()) > max_words:
            parts.append("\n".join([lead, *buf] if lead else buf))
            buf = []
        buf.append(line)
    parts.append("\n".join([lead, *buf] if lead else buf))
    return parts


def chunk_document(doc: PolicyDoc) -> list[Chunk]:
    rows = extract_rows(doc.path)
    by_page: dict[int, list[Row]] = {}
    for r in rows:
        by_page.setdefault(r.page, []).append(r)
    skip = {p for p, rs in by_page.items() if p == 1 or _is_contents_page(rs)}
    return chunk_rows([r for r in rows if r.page not in skip], doc)
