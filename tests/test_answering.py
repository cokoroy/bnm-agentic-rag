from fakes import FakeLLM, FakeRetriever, make_hit

from bnm_rag.answering import NOT_FOUND, clean_citations, normal_rag


def test_citations_to_sources_that_do_not_exist_are_removed():
    text, used = clean_citations("Yes [1]. Also [7]. And [2, 1].", n_sources=2)
    assert text == "Yes [1]. Also. And [2][1]."
    assert used == [1, 2]


def test_normal_rag_searches_once_with_the_question_as_typed():
    hit = make_hit()
    retriever = FakeRetriever({"how long?": [hit]})
    result = normal_rag("how long?", retriever, FakeLLM())
    assert len(retriever.searches) == 1
    assert result.answer == "Within 20 working days [1]."
    assert [s.chunk.id for s in result.cited] == [hit.chunk.id]


def test_model_saying_not_found_is_marked_as_a_refusal():
    result = normal_rag("q", FakeRetriever({}), FakeLLM(answer=NOT_FOUND))
    assert result.refused and result.cited == []


def test_other_bracket_styles_count_as_citations():
    """gpt-oss models cite like this: 【3】 or 【3†L1-L4】."""
    text, used = clean_citations("Within 5 days【3】. Or 10【1†L2-L4】.", n_sources=3)
    assert text == "Within 5 days[3]. Or 10[1]." and used == [1, 3]
