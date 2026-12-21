"""The cloud model, tested against a stand-in for the HTTP service, so no key is needed."""
import json

import httpx
import pytest

from bnm_rag.llm import CloudLLM, CloudLimitReached, make_llm

SCHEMA = {"type": "object", "properties": {"enough": {"type": "boolean"}}, "required": ["enough"]}


def cloud(handler):
    return CloudLLM("openai/gpt-oss-120b", "test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)), retries=0)


def completion(content):
    message = {"role": "assistant", "content": content}
    return httpx.Response(200, json={"id": "1", "object": "chat.completion", "created": 1, "model": "m",
                                     "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})


def test_structured_reply_is_parsed_and_the_schema_is_sent():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return completion('{"enough": true}')

    assert cloud(handler).json("grade", "p", SCHEMA) == {"enough": True}
    assert seen["response_format"]["json_schema"]["schema"] == SCHEMA


def test_reply_that_breaks_the_schema_counts_as_no_decision():
    assert cloud(lambda r: httpx.Response(400, json={"error": {"message": "schema"}})).json("grade", "p", SCHEMA) == {}


def test_answer_is_streamed_piece_by_piece():
    parts = [{"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
              "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}]} for t in ("Within ", "20 days")]
    body = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
    llm = cloud(lambda r: httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}))
    assert list(llm.stream("p")) == ["Within ", "20 days"]


def test_free_limit_is_reported_as_its_own_error():
    limited = lambda r: httpx.Response(429, json={"error": {"message": "slow down"}})  # noqa: E731
    with pytest.raises(CloudLimitReached):
        cloud(limited).json("plan", "p", SCHEMA)
    with pytest.raises(CloudLimitReached):
        list(cloud(limited).stream("p"))


def test_model_name_decides_where_it_runs(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert type(make_llm("cloud:openai/gpt-oss-120b")).__name__ == "CloudLLM"
    assert type(make_llm("qwen3:4b-instruct")).__name__ == "LLM"
