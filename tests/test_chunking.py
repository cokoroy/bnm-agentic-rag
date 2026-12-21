"""Chunking is checked on the real PDFs: citations are only as good as this step."""
import pytest

from bnm_rag.chunking import Row, chunk_document, chunk_rows, split_long
from bnm_rag.config import DOCS


def row(text, x=72, page=1, bold=False, size=12.0):
    return Row(page=page, x=x, text=text, bold=bold, size=size)


DOC = DOCS["outsourcing"]


def test_numbered_paragraph_becomes_one_chunk_with_section_and_level():
    chunks = chunk_rows(
        [row("9 Outsourcing process", bold=True), row("S 9.1 A bank must do this", x=40), row("and that.", x=108)], DOC
    )
    c = chunks[-1]
    assert (c.para, c.section, c.level) == ("9.1", "9 Outsourcing process", "S")
    assert c.text == "A bank must do this and that."


def test_wrapped_cross_reference_does_not_start_a_new_paragraph():
    chunks = chunk_rows(
        [row("8 Rules", bold=True), row("8.1 As required under paragraphs"), row("8.10 and 8.13 of this policy.", x=72)], DOC
    )
    assert [c.para for c in chunks] == ["8.1"]
    assert "8.10 and 8.13" in chunks[0].text


def test_paragraph_over_two_pages_keeps_both_pages():
    chunks = chunk_rows([row("7 Board", bold=True), row("7.1 First half", page=3), row("second half", x=108, page=4)], DOC)
    assert (chunks[0].page, chunks[0].page_end) == (3, 4)


def test_long_paragraph_splits_at_list_items_and_repeats_the_lead_in():
    text = "A bank must ensure:\n" + "\n".join(f"({c}) " + "word " * 60 for c in "abcdefgh")
    parts = split_long(text, max_words=200)
    assert len(parts) > 1
    assert all(p.startswith("A bank must ensure:") for p in parts)
    assert all(f"({c})" in "\n".join(parts) for c in "abcdefgh")


@pytest.mark.parametrize(
    "doc_id, para, page, phrase",
    [
        ("rmit", "10.10", 15, "source code reviews"),
        ("rmit", "10.7", 15, "physically segregate the production"),
        ("complaints", "9.2", 9, "centralised complaints platform"),
        ("complaints", "4.1", 4, "1 April 2026"),
        ("ftfc", "10.8", 14, "performance measures"),
        ("outsourcing", "8.7", 9, "material outsourcing"),
        ("ekyc", "8.7", 9, "authentication factors"),
        ("ekyc", "8.10", 9, "identifying and verifying an individual"),
    ],
)
def test_real_paragraphs_land_on_the_right_page(doc_id, para, page, phrase):
    match = [c for c in chunk_document(DOCS[doc_id]) if c.para == para]
    assert match, f"{doc_id} {para} not found"
    assert match[0].page == page
    assert phrase in " ".join(" ".join(c.text for c in match).split())


@pytest.mark.parametrize("doc_id", list(DOCS))
def test_no_headers_contents_page_or_duplicate_ids(doc_id):
    chunks = chunk_document(DOCS[doc_id])
    assert len({c.id for c in chunks}) == len(chunks)
    body = "\n".join(c.text for c in chunks)
    assert "Issued on: " not in body
    assert "........" not in body


def test_unnumbered_heading_labels_the_paragraph_after_it():
    chunks = chunk_rows(
        [row("10 Ops", bold=True), row("10.1 First rule goes here"), row("Patch Management", bold=True, x=140), row("10.2 Second rule goes here")], DOC
    )
    assert "Patch" not in chunks[0].text
    assert chunks[1].section == "10 Ops > Patch Management"


def test_bold_mention_of_an_appendix_does_not_end_the_body():
    chunks = chunk_rows(
        [row("10 Ops", bold=True), row("10.1 See the controls in"), row("Appendix 5.", bold=True, x=140), row("10.2 Second rule goes here")], DOC
    )
    assert [c.para for c in chunks] == ["10.1", "10.2"]


def test_split_appendix_chunks_each_carry_their_own_page():
    rows = [row("Appendix 1 Controls", bold=True, page=5)]
    rows += [row(f"{i}. " + "word " * 60, page=5 + i // 5, x=72) for i in range(1, 15)]
    chunks = chunk_rows(rows, DOC)
    assert chunks[0].page == 5 and chunks[-1].page >= 7


@pytest.mark.parametrize("doc_id", list(DOCS))
def test_no_paragraph_numbers_are_skipped(doc_id):
    seen = [tuple(map(int, c.para.split("."))) for c in chunk_document(DOCS[doc_id]) if c.para]
    gaps = [(a, b) for a, b in zip(seen, seen[1:]) if a[0] == b[0] and b[1] > a[1] + 1]
    assert gaps == []


def test_short_bold_table_cells_stay_in_one_appendix_chunk():
    rows = [row("Appendix II Turnaround time", bold=True), row("Requirement Turnaround time", bold=True),
            row("(A) Acknowledgement", bold=True), row("within one working day of receipt")]
    chunks = chunk_rows(rows, DOC)
    assert len(chunks) == 1 and "Acknowledgement" in chunks[0].text


def test_footnotes_are_kept_apart_from_the_rule_they_interrupt():
    chunks = chunk_rows(
        [row("11 Time", bold=True), row("11.8 A bank gets ten more days"), row("Including any reissued version of the document here", size=10.0),
         row("to resolve such cases.", page=2)], DOC
    )
    rule = next(c for c in chunks if c.para == "11.8")
    note = next(c for c in chunks if c.section.endswith("Footnotes"))
    assert rule.text == "A bank gets ten more days to resolve such cases."
    assert "reissued" in note.text and note.para == ""
