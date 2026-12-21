"""Writing a cited answer from retrieved paragraphs, and the normal RAG baseline."""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import DOCS, TOP_K
from .retrieval import Hit

NOT_FOUND = "I could not find this in the policy documents."

ANSWER_PROMPT = """You are a compliance assistant for Bank Negara Malaysia (BNM) policy documents.
Answer the question using ONLY the numbered sources below.

Rules:
- Put the source number in square brackets after each fact, like [1].
- Give exact figures, time limits and conditions as the source states them.
- State the main rule first, then any extension or exception to it.
- Only use sources that answer the question. Ignore the others.
- If the question compares documents, cover each document separately.
- Be brief: at most 6 sentences or bullet points.
- If the sources do not contain the answer, reply with exactly: {not_found}

Sources:
{sources}

Question: {question}
Answer:"""


@dataclass
class Result:
    answer: str
    sources: list[Hit]  # everything the model was shown, in citation order
    cited: list[Hit]
    refused: bool
    seconds: float = 0.0
    steps: list[dict] = field(default_factory=list)


def source_label(hit: Hit) -> str:
    c = hit.chunk
    pages = f"p. {c.page}" if c.page == c.page_end else f"pp. {c.page}-{c.page_end}"
    kind = {"S": ", Standard", "G": ", Guidance"}.get(c.level, "")
    short = DOCS[c.doc_id].short if c.doc_id in DOCS else c.doc_title
    return f"{short}, {c.label}, {pages}{kind}"


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{i}] {source_label(h)} ({h.chunk.section})\n{h.chunk.text}" for i, h in enumerate(hits, 1))
    return ANSWER_PROMPT.format(sources=sources, question=question, not_found=NOT_FOUND)


def clean_citations(text: str, n_sources: int) -> tuple[str, list[int]]:
    """Normalise [2, 1] to [2][1], 【3】 to [3], and drop numbers that match no source."""
    used: set[int] = set()

    def fix(match: re.Match) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match[0])]
        valid = [n for n in numbers if 1 <= n <= n_sources]
        used.update(valid)
        return "".join(f"[{n}]" for n in valid)

    text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)
    text = re.sub(r"\[\d+(?:\s*[,;]\s*\d+)*\]", fix, text)
    text = re.sub(r"[ \t]+([.,;])", r"\1", text)
    return text.strip(), sorted(used)


def write_answer(question: str, hits: list[Hit], llm, on_token: Callable[[str], None] | None = None) -> Result:
    raw = ""
    for token in llm.stream(build_prompt(question, hits)):
        raw += token
        if on_token:
            on_token(token)
    text, used = clean_citations(raw, len(hits))
    refused = not text or NOT_FOUND.rstrip(".").lower() in text.lower()[:120]
    if refused:
        return Result(NOT_FOUND, hits, [], True)
    return Result(text, hits, [hits[n - 1] for n in used], False)


def normal_rag(question: str, retriever, llm, doc_ids=None, on_token=None, on_step=None) -> Result:
    """The baseline: one search with the question as typed, then one answer."""
    start = time.time()
    hits = retriever.search(question, TOP_K, doc_ids)
    step = {"node": "retrieve", "title": "Searched once", "detail": question, "hits": hits, "seconds": time.time() - start}
    if on_step:
        on_step(step)
    result = write_answer(question, hits, llm, on_token)
    result.steps, result.seconds = [step], time.time() - start
    return result
