"""Uploading, replacing, deleting and restoring policies, with a stand-in for the embedding model."""
import json

import pymupdf
import pytest

from bnm_rag import config, library, retrieval
from bnm_rag.config import DOCS, INDEX_DIR
from bnm_rag.library import NotAdded, ORIGINALS


@pytest.fixture(autouse=True)
def own_library(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(retrieval, "embed", lambda texts, on_gpu=False: [[1.0] + [0.0] * 1023 for _ in texts])
    monkeypatch.setattr(retrieval, "release", lambda: None)
    yield
    library._show(ORIGINALS)


def make_pdf(title="Climate Risk", issued="1 March 2026", reference="BNM/RH/PD 028-200", kind="Policy Document", paragraphs=8) -> bytes:
    pdf = pymupdf.open()
    cover = pdf.new_page(width=595, height=842)
    cover.insert_text((85, 380), title, fontsize=22)
    cover.insert_text((85, 410), kind, fontsize=18)
    cover.insert_text((85, 760), f"Issued on: {issued}" if issued else "", fontsize=10)
    cover.insert_text((400, 760), reference, fontsize=10)
    page = pdf.new_page(width=595, height=842)
    page.insert_text((85, 100), "1 Scenario testing", fontsize=12, fontname="hebo")
    for n in range(1, paragraphs + 1):
        page.insert_text((85, 100 + 30 * n), f"1.{n} A bank must run climate scenario number {n} every year.", fontsize=12)
    return pdf.tobytes()


def index_ids():
    return retrieval.open_collection(config.LIBRARY_DIR).get(include=[])["ids"]


def saved_chunks():
    return json.loads((config.LIBRARY_DIR / "chunks.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("doc", ORIGINALS.values(), ids=list(ORIGINALS))
def test_details_read_from_the_real_covers_match_the_ones_typed_by_hand(doc):
    with pymupdf.open(doc.path) as pdf:
        found = library.read_details(pdf, doc.filename)
    assert (found.issued, found.reference, found.draft) == (doc.issued, doc.reference, False)
    assert library.older_version(found) == doc


def test_adding_a_policy_makes_it_searchable_by_name_and_keeps_the_rest():
    before = (INDEX_DIR / "chunks.json").read_bytes()
    message = library.add("x.pdf", make_pdf(), lambda _: None)
    assert "Added Climate Risk, issued 1 March 2026. 8 numbered paragraphs" in message
    assert list(DOCS) == [*ORIGINALS, "climaterisk"]
    assert DOCS["climaterisk"].path.exists() and "scenario testing" in DOCS["climaterisk"].about
    assert retrieval.named_paragraphs("What does the Climate Risk policy say in 1.3?") == ("1.3", ["climaterisk"])
    assert len(index_ids()) == len(saved_chunks()) == len(json.loads(before)) + 8
    assert (INDEX_DIR / "chunks.json").read_bytes() == before


def test_a_newer_version_replaces_the_old_one_and_older_or_equal_ones_are_refused():
    library.add("a.pdf", make_pdf(), lambda _: None)
    first = DOCS["climaterisk"].path
    message = library.add("b.pdf", make_pdf(issued="2 April 2026", paragraphs=6), lambda _: None)
    assert "Replaced" in message and "1 March 2026 version is now 2 April 2026" in message
    assert len(DOCS) == 6 and not first.exists()
    assert sum(c["doc_id"] == "climaterisk" for c in saved_chunks()) == 6
    with pytest.raises(NotAdded, match="already in the list"):
        library.add("b.pdf", make_pdf(issued="2 April 2026"), lambda _: None)
    with pytest.raises(NotAdded, match="newer version"):
        library.add("a.pdf", make_pdf(), lambda _: None)


def test_replacing_an_original_keeps_its_name_and_reset_brings_it_back():
    library.add("new.pdf", make_pdf(title="Outsourcing", issued="1 June 2026", reference="BNM/RH/PD 028-93"), lambda _: None)
    assert DOCS["outsourcing"].issued == "1 June 2026" and len(DOCS) == 5
    library.reset()
    assert DOCS == ORIGINALS and not library.changed() and library.index_dir() == INDEX_DIR
    assert not list((config.LIBRARY_DIR / "pdfs").glob("*"))


def test_an_exposure_draft_does_not_replace_the_policy_in_force():
    library.add("draft.pdf", make_pdf(title="Outsourcing", issued="1 June 2026", reference="BNM/RH/ED 028-93", kind="Exposure Draft"), lambda _: None)
    assert DOCS["outsourcing"] == ORIGINALS["outsourcing"]
    assert "Outsourcing (exposure draft)" in [d.title for d in DOCS.values()]


def test_deleting_removes_the_text_from_search_and_survives_a_restart():
    library.remove("rmit")
    assert not any(i.startswith("rmit-") for i in index_ids())
    assert not any(c["doc_id"] == "rmit" for c in saved_chunks())
    assert ORIGINALS["rmit"].path.exists()
    library._show(ORIGINALS)
    library.load()
    assert "rmit" not in DOCS and len(DOCS) == 4


def test_files_that_cannot_be_used_are_refused_and_leave_nothing_behind():
    blank = pymupdf.open()
    blank.new_page()
    for data, reason in ((b"hello", "not a readable PDF"), (b"", "not a readable PDF"), (blank.tobytes(), "scan")):
        with pytest.raises(NotAdded, match=reason):
            library.add("x.pdf", data, lambda _: None)
    assert not library.changed() and DOCS == ORIGINALS


def test_a_failed_embedding_changes_nothing(monkeypatch):
    def broken(*_, **__):
        raise ConnectionError

    monkeypatch.setattr(retrieval, "embed", broken)
    with pytest.raises(ConnectionError):
        library.add("x.pdf", make_pdf(), lambda _: None)
    assert not library.changed() and DOCS == ORIGINALS
    assert not list((config.LIBRARY_DIR / "pdfs").glob("*"))


def test_a_pdf_without_paragraph_numbers_is_added_with_a_warning():
    assert "cite pages only" in library.add("x.pdf", make_pdf(paragraphs=1), lambda _: None)


def test_uploading_again_after_a_reset_starts_from_the_original_five():
    library.add("a.pdf", make_pdf(), lambda _: None)
    library.remove("rmit")
    library.reset()
    library.add("a.pdf", make_pdf(), lambda _: None)
    assert list(DOCS) == [*ORIGINALS, "climaterisk"]
    assert sorted(index_ids()) == sorted(c["id"] for c in saved_chunks())
    assert any(i.startswith("rmit-") for i in index_ids())
