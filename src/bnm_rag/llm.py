"""The language model: Ollama on this computer, or a cloud service with the OpenAI API, such as Groq."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator

import ollama

from .config import CLOUD_PREFIX, CLOUD_URL, LLM_MODEL, OLLAMA_HOST


def thinks(model: str) -> bool:
    """Qwen3 models think out loud first unless told not to, which is too slow on a laptop."""
    return model.split("/")[-1].startswith("qwen3") and "instruct" not in model


class LLM:
    def __init__(self, model: str = LLM_MODEL) -> None:
        self.model = model
        self.extra = {"think": False} if thinks(model) else {}
        self.client = ollama.Client(host=OLLAMA_HOST)
        self.options = {"temperature": 0, "num_ctx": 6144, "seed": 7}
        # 99 = put the whole model on the GPU if there is one. Set BNM_NUM_GPU=0 for CPU only.
        self.options["num_gpu"] = int(os.getenv("BNM_NUM_GPU", "99"))

    def json(self, task: str, prompt: str, schema: dict) -> dict:
        """Short structured decision. Ollama constrains the output to the schema."""
        reply = self.client.chat(
            model=self.model, messages=[{"role": "user", "content": prompt}], format=schema,
            options=self.options | {"num_predict": 300}, keep_alive="30m", **self.extra,
        )
        try:
            return json.loads(reply.message.content)
        except json.JSONDecodeError:
            return {}

    def stream(self, prompt: str) -> Iterator[str]:
        for part in self.client.chat(
            model=self.model, messages=[{"role": "user", "content": prompt}], stream=True,
            options=self.options | {"num_predict": 450}, keep_alive="30m", **self.extra,
        ):
            yield part.message.content


class CloudLimitReached(RuntimeError):
    """The free plan's requests or tokens are used up for now."""


class CloudLLM:
    def __init__(self, model: str, api_key: str, http_client=None, retries: int = 4) -> None:
        import openai

        self.openai = openai
        self.model = model
        # The client waits as long as the service asks before each retry, which rides out per-minute limits.
        self.client = openai.OpenAI(api_key=api_key, base_url=CLOUD_URL, http_client=http_client, max_retries=retries, timeout=60)
        self.options = {"temperature": 0, "seed": 7}
        if "gpt-oss" in model:
            self.options["reasoning_effort"] = "low"

    def json(self, task: str, prompt: str, schema: dict) -> dict:
        try:
            reply = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], max_completion_tokens=800,
                response_format={"type": "json_schema", "json_schema": {"name": task.replace("-", "_"), "schema": schema}}, **self.options,
            )
            return json.loads(reply.choices[0].message.content or "")
        except self.openai.RateLimitError as error:
            raise CloudLimitReached from error
        except (self.openai.BadRequestError, json.JSONDecodeError):
            return {}  # the agent treats this as "no decision" and falls back

    def stream(self, prompt: str) -> Iterator[str]:
        try:
            for part in self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}], stream=True, max_completion_tokens=1000, **self.options,
            ):
                if part.choices and part.choices[0].delta.content:
                    yield part.choices[0].delta.content
        except self.openai.RateLimitError as error:
            raise CloudLimitReached from error


def make_llm(model: str):
    if model.startswith(CLOUD_PREFIX):
        return CloudLLM(model.removeprefix(CLOUD_PREFIX), os.environ["GROQ_API_KEY"])
    return LLM(model)
