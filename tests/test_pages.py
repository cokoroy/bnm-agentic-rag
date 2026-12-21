from bnm_rag.config import DOCS
from bnm_rag.pages import paragraph_area


def test_area_covers_only_the_cited_paragraph():
    import pymupdf

    with pymupdf.open(DOCS["complaints"].path) as pdf:
        text = pdf[10].get_text(clip=paragraph_area(pdf[10], "11.6"))
    assert "20 working days" in text
    assert "simple cases" not in text and "11.7" not in text
