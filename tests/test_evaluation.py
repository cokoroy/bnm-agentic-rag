import pytest
from fakes import make_hit

from bnm_rag.answering import Result
from bnm_rag.chunking import chunk_document
from bnm_rag.config import DOCS
from bnm_rag.evaluation import load_questions, matches, score

SIMPLE = {"id": "x", "type": "direct", "question": "q", "evidence": [["complaints:11.6"]], "facts": [r"20 working days"]}


def test_right_answer_with_right_citation_scores_on_everything():
    hit = make_hit()
    s = score(SIMPLE, Result("Within 20 working days [1].", [hit], [hit], False))
    assert (s["retrieved"], s["correct"], s["cited"]) == (True, True, True)


def test_right_answer_with_wrong_citation_fails_only_the_citation():
    good, bad = make_hit(), make_hit(para="9.1")
    s = score(SIMPLE, Result("Within 20 working days [2].", [good, bad], [bad], False))
    assert (s["retrieved"], s["correct"], s["cited"]) == (True, True, False)


def test_unanswerable_question_is_correct_only_when_refused():
    q = {"id": "u", "type": "unanswerable", "question": "q", "evidence": [], "facts": []}
    assert score(q, Result("not found", [], [], True))["correct"]
    assert not score(q, Result("It is 3% [1].", [], [], False))["correct"]


def test_appendix_evidence_matches_by_page():
    assert matches("ekyc:p18", make_hit(doc="ekyc", para="", page=18).chunk)
    assert not matches("ekyc:p19", make_hit(doc="ekyc", para="", page=18).chunk)


@pytest.mark.parametrize("q", load_questions(), ids=lambda q: q["id"])
def test_every_expected_fact_really_is_in_the_paragraph_named(q):
    """Guards against a wrong answer key."""
    import re

    chunks = [c for d in DOCS.values() for c in chunk_document(d)] if not CHUNKS else CHUNKS
    CHUNKS[:] = chunks
    text = ""
    for group in q["evidence"]:
        for ref in group:
            found = [c for c in chunks if matches(ref, c)]
            assert found, f"{ref} does not exist"
            text += " ".join(" ".join(c.text for c in found).split()) + " "
    for fact in q["facts"]:
        assert re.search(fact, text, re.I), fact


CHUNKS: list = []
