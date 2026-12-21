from fakes import FakeLLM, FakeRetriever, make_hit, plan

from bnm_rag.agent import run_agent
from bnm_rag.answering import NOT_FOUND


def nodes(result):
    return [s["node"] for s in result.steps]


def test_clear_evidence_goes_straight_to_an_answer_without_a_model_grade():
    llm = FakeLLM(plan("complex case time"))
    result = run_agent("How long?", FakeRetriever({"How long?": [make_hit()]}), llm)
    assert nodes(result) == ["route", "retrieve", "grade", "answer"]
    assert llm.calls == ["plan", "answer"]
    assert result.answer.endswith("[1].") and not result.refused


def test_weak_evidence_triggers_a_rewrite_and_a_wider_second_search():
    retriever = FakeRetriever({"better": [make_hit()]})
    result = run_agent("How long?", retriever, FakeLLM(plan("bad"), rewrites=["better"]))
    assert nodes(result) == ["route", "retrieve", "grade", "rewrite", "retrieve", "grade", "answer"]
    assert retriever.searches[-1] == ("better", ())


def test_gives_up_after_two_retries_and_says_not_found():
    retriever = FakeRetriever({})
    llm = FakeLLM(plan("bad"), judge=False)
    result = run_agent("Something obscure", retriever, llm)
    assert result.refused and result.cited == []
    assert llm.calls.count("rewrite") == 2
    assert "answer" not in llm.calls


def test_out_of_scope_question_is_refused_without_retries():
    llm = FakeLLM(plan("weather", in_scope=False))
    result = run_agent("Will it rain?", FakeRetriever({}), llm)
    assert result.refused and llm.calls == ["plan"]


def test_wrong_out_of_scope_guess_is_overruled_by_strong_evidence():
    llm = FakeLLM(plan("complex case time", in_scope=False))
    result = run_agent("How long?", FakeRetriever({"How long?": [make_hit()]}), llm)
    assert not result.refused


def test_comparison_only_retries_the_half_that_failed():
    ekyc = make_hit(doc="ekyc", para="8.24")
    retriever = FakeRetriever({"alpha rules": [make_hit()], "beta again": [ekyc]})
    llm = FakeLLM(plan("alpha rules", "beta rules"), rewrites=["beta again"], answer="Done [1].")
    result = run_agent("Compare alpha and beta rules", retriever, llm)
    assert [q for q, _ in retriever.searches] == ["alpha rules", "beta rules", "beta again"]
    assert {h.chunk.doc_id for h in result.cited} == {"complaints", "ekyc"}


def test_borderline_evidence_is_judged_by_the_model():
    llm = FakeLLM(plan("q"), judge=True)
    run_agent("q?", FakeRetriever({"q?": [make_hit(score=0.4)]}), llm)
    assert llm.calls == ["plan", "grade", "answer"]


def test_unusable_plan_falls_back_to_the_original_question():
    retriever = FakeRetriever({"How long?": [make_hit()]})
    result = run_agent("How long?", retriever, FakeLLM({"kind": "single", "searches": []}))
    assert retriever.searches[0] == ("How long?", ()) and not result.refused


def test_model_gets_a_last_look_before_an_in_scope_question_is_refused():
    llm = FakeLLM(plan("bad"), judge=True)
    result = run_agent("Odd wording", FakeRetriever({}), llm)
    assert llm.calls.count("grade") == 1 and not result.refused


def test_single_question_is_searched_in_the_users_own_words():
    """The planner's paraphrase can drift, so it is only used when it is needed."""
    retriever = FakeRetriever({"How long for complex cases?": [make_hit()]})
    run_agent("How long for complex cases?", retriever, FakeLLM(plan("staff training rules")))
    assert retriever.searches == [("How long for complex cases?", ())]


def test_follow_up_is_searched_with_the_completed_question():
    retriever = FakeRetriever({"time limit for complex complaints": [make_hit()]})
    run_agent("And complex ones?", retriever, FakeLLM(plan("time limit for complex complaints")),
              history="User: time limit for simple complaints?\nAssistant: 5 days")
    assert retriever.searches[0][0] == "time limit for complex complaints"


def test_document_filter_is_used_only_when_the_question_names_the_document():
    llm = FakeLLM(plan("What does the outsourcing policy say on logs?", "How long are logs kept?", docs=("ekyc",)))
    retriever = FakeRetriever({})
    run_agent("What does the outsourcing policy say on logs, and how long are logs kept?", retriever, llm)
    assert retriever.searches[0][1] == ("outsourcing",)
    assert retriever.searches[1][1] == ()


def test_planned_search_unrelated_to_the_question_is_dropped():
    llm = FakeLLM(plan("staff training rules", "complex complaint time limit"))
    retriever = FakeRetriever({"complex complaint time limit": [make_hit()]})
    run_agent("Compare the complex complaint limit and the simple complaint limit", retriever, llm)
    assert "staff training rules" not in [q for q, _ in retriever.searches]


def test_model_finding_no_answer_in_the_sources_sends_the_agent_back_to_search():
    class Fussy(FakeLLM):
        def stream(self, prompt):
            self.answer = "Yes [1]." if "20 working days" in prompt else NOT_FOUND
            return super().stream(prompt)

    retriever = FakeRetriever({"How long?": [make_hit(text="Same topic only.", para="9.9")], "better": [make_hit()]})
    result = run_agent("How long?", retriever, Fussy(plan("How long?"), rewrites=["better"]))
    assert nodes(result) == ["route", "retrieve", "grade", "answer", "rewrite", "retrieve", "grade", "answer"]
    assert not result.refused


def test_last_try_with_some_match_lets_the_answer_step_decide():
    retriever = FakeRetriever({"Odd wording": [make_hit(score=0.33)]})
    result = run_agent("Odd wording", retriever, FakeLLM(plan("Odd wording"), judge=False))
    assert nodes(result)[-1] == "answer" and not result.refused


def test_refusal_still_reports_the_paragraphs_that_were_considered():
    result = run_agent("Something obscure", FakeRetriever({}), FakeLLM(plan("x"), judge=False))
    assert result.refused and result.sources


def test_each_part_is_answered_from_its_own_sources_with_shared_numbering():
    class PerPart(FakeLLM):
        def stream(self, prompt):
            self.answer = "Four hours [1]." if "four hours" in prompt else "Twenty days [2]."
            return super().stream(prompt)

    downtime = make_hit(doc="rmit", para="10.32", text="Not more than four hours.")
    first, second = make_hit(para="11.5", text="Five days."), make_hit()
    retriever = FakeRetriever({"downtime limit": [downtime], "complaint limit": [first, second]})
    result = run_agent("Compare the downtime limit and the complaint limit", retriever, PerPart(plan("downtime limit", "complaint limit")))
    assert "Four hours [1]." in result.answer and "Twenty days [3]." in result.answer
    assert [h.chunk.para for h in result.cited] == ["10.32", "11.6"]


def test_part_that_cannot_be_answered_is_named_and_the_rest_is_kept():
    retriever = FakeRetriever({"alpha rules": [make_hit()]})
    result = run_agent("Compare alpha rules and beta rules", retriever, FakeLLM(plan("alpha rules", "beta rules"), judge=False))
    assert not result.refused
    assert "beta rules" in result.answer and NOT_FOUND in result.answer


def test_plan_that_forgets_half_of_the_question_is_not_used():
    question = "What must be tested before retiring a critical system, and what training must complaints staff get?"
    retriever = FakeRetriever({question: [make_hit()]})
    llm = FakeLLM(plan("What training must complaints staff get?", "What complaints training must staff get?"))
    run_agent(question, retriever, llm)
    assert retriever.searches[0][0] == question


def test_match_on_a_rewritten_search_is_judged_against_the_real_question():
    """The rewrite is a guess at the rule, so matching the guess is not proof of an answer."""
    llm = FakeLLM(plan("x"), rewrites=["guess", "guess two"], judge=False)
    run_agent("Odd wording", FakeRetriever({"guess": [make_hit()], "guess two": [make_hit()]}), llm)
    assert llm.calls.count("grade") == 2
