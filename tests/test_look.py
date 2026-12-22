from bnm_rag.answering import Result
from bnm_rag.chunking import Chunk
from bnm_rag.look import first_citation, hit_table, mark_citations
from bnm_rag.retrieval import Hit


def hit(doc_id, score=0.5):
    fields = {name: "" for name in Chunk.__dataclass_fields__} | {"doc_id": doc_id, "page": 1, "page_end": 1}
    return Hit(Chunk(**fields), score)


def test_only_real_citations_are_marked():
    sources = [hit("complaints"), hit("outsourcing")]
    marked = mark_citations(Result("Next day [1][2]. See [9] and [the Act].", sources, sources, False))
    assert marked == r"Next day :primary[**\[1\]**]:primary[**\[2\]**]. See [9] and [the Act]."


def test_the_page_shown_first_is_the_one_cited_first():
    sources = [hit("rmit"), hit("complaints"), hit("outsourcing")]
    assert first_citation(Result("Rule [3]. Extra [1].", sources, [sources[0], sources[2]], False)) == 3


def test_text_from_documents_is_escaped():
    assert "<b>" not in hit_table([hit("rmit")], lambda h: "<b>bad</b>")
