"""Scores both modes against the test set, with plain rules instead of an LLM judge."""
from __future__ import annotations

import json
import re

import yaml

from .answering import Result
from .chunking import Chunk
from .config import EVAL_DIR

QUESTIONS_FILE = EVAL_DIR / "questions.yaml"
RESULTS_FILE = EVAL_DIR / "results.json"
RETRIEVAL_FILE = EVAL_DIR / "retrieval.json"


def load_questions() -> list[dict]:
    return yaml.safe_load(QUESTIONS_FILE.read_text(encoding="utf-8"))


def load_json(path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def matches(ref: str, chunk: Chunk) -> bool:
    """ref is "doc:10.32" for a paragraph or "doc:p47" for an appendix page."""
    doc, place = ref.split(":")
    if chunk.doc_id != doc:
        return False
    if place.startswith("p"):
        return not chunk.para and chunk.page <= int(place[1:]) <= chunk.page_end
    return chunk.para == place


def covers(evidence: list[list[str]], chunks: list[Chunk]) -> bool:
    return all(any(matches(ref, c) for ref in group for c in chunks) for group in evidence)


def score(question: dict, result: Result) -> dict:
    answerable = bool(question["evidence"])
    answer = " ".join(result.answer.split())
    if answerable:
        correct = not result.refused and all(re.search(f, answer, re.I) for f in question["facts"])
    else:
        correct = result.refused
    return {
        "id": question["id"], "type": question["type"], "split": question.get("split", "tuning"),
        "question": question["question"], "answer": result.answer,
        "refused": result.refused, "seconds": round(result.seconds, 1), "correct": correct,
        "retrieved": covers(question["evidence"], [h.chunk for h in result.sources]) if answerable else None,
        "cited": covers(question["evidence"], [h.chunk for h in result.cited]) if answerable else None,
        "path": [s["node"] for s in result.steps],
    }
