from bnm_rag.llm import thinks


def test_slow_thinking_is_switched_off_only_on_models_that_have_it():
    assert thinks("qwen3:4b") and thinks("qwen3.5:4b")
    assert not thinks("qwen2.5:3b") and not thinks("qwen3:4b-instruct")
