"""Pictures of cited PDF pages with the cited paragraph highlighted."""
from __future__ import annotations

import re

import pymupdf

from .config import DOCS


def paragraph_area(page: pymupdf.Page, para: str) -> pymupdf.Rect:
    """From the paragraph's number down to the next number in the margin. The whole page if not found."""
    margin = sorted((w[1], re.sub(r"^[SG]", "", w[4])) for w in page.get_text("words") if w[0] < 105)
    numbers = [(y, m[0]) for y, word in margin if (m := re.match(r"\d{1,2}\.\d{1,2}", word))]
    area = pymupdf.Rect(page.rect)
    for i, (y, number) in enumerate(numbers):
        if para and number == para:
            area.y0 = y - 2
            if i + 1 < len(numbers):
                area.y1 = numbers[i + 1][0] - 2
            break
    return area


def page_image(doc_id: str, page_number: int, para: str, text: str) -> bytes:
    with pymupdf.open(DOCS[doc_id].path) as pdf:
        page = pdf[page_number - 1]
        area = paragraph_area(page, para)
        words = text.split()
        for start in range(0, len(words), 5):
            phrase = " ".join(words[start : start + 5])
            if len(phrase) > 12:
                for quad in page.search_for(phrase, quads=True, clip=area):
                    page.add_highlight_annot(quad)
        return page.get_pixmap(dpi=110).tobytes("png")
