from bnm_rag.chunking import Chunk
from bnm_rag.retrieval import KeywordIndex, fuse, tokenize


def chunk(id_, text, doc="rmit", para="1.1"):
    return Chunk(id_, doc, doc, "1 Section", para, "S", 1, 1, text)


def test_tokenizer_keeps_paragraph_numbers_and_hyphenated_terms_whole():
    assert tokenize("RMiT 10.10 covers e-KYC, right?") == ["rmit", "10.10", "covers", "e-kyc", "right"]


def test_keyword_search_finds_an_exact_paragraph_number():
    chunks = [chunk("a", "general text about systems", para="10.4"), chunk("b", "general text about systems", para="10.5"),
              chunk("c", "unrelated words entirely", para="2.1")]
    assert KeywordIndex(chunks).search("what does 10.4 say", k=1)[0] == "a"


def test_keyword_search_can_be_limited_to_documents():
    chunks = [chunk("a", "penalty rules", doc="rmit"), chunk("b", "penalty rules", doc="ekyc"), *[chunk(f"f{i}", "other words", doc="ftfc") for i in range(5)]]
    assert KeywordIndex(chunks).search("penalty", k=5, doc_ids=["ekyc"]) == ["b"]


def test_fusion_prefers_a_chunk_both_searches_found():
    assert fuse([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"


def test_question_naming_a_paragraph_is_recognised():
    from bnm_rag.retrieval import named_paragraphs

    assert named_paragraphs("What does RMiT 10.10 say?") == ("10.10", ["rmit"])
    assert named_paragraphs("explain paragraph 8.7 of the e-KYC policy") == ("8.7", ["ekyc"])
    assert named_paragraphs("Is a 99.95 uptime needed?") is None


def test_final_order_respects_meaning_search_when_the_reranker_is_unsure():
    """Everyday wording scores near zero with the reranker, so its order alone is not trusted."""
    from bnm_rag.retrieval import final_order

    vector = ["right", "b", "c", "d", "e", "f"]
    reranked = ["b", "x", "y", "z", "right", "c"]
    assert "right" in final_order(reranked, vector)[:2]
