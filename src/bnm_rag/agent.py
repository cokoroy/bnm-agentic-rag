"""The agentic RAG loop, as a LangGraph state machine.

route -> retrieve -> grade -> answer
                       |          |-> rewrite, if the model finds no answer in the sources
                       |-> rewrite -> retrieve ... (at most twice in total)
                       |-> refuse
"""
from __future__ import annotations

import operator
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .answering import NOT_FOUND, Result, write_answer
from .config import DOCS, MAX_RETRIES, TOP_K
from .retrieval import Hit, named_documents, tokenize

STRONG = 0.75  # reranker score that counts as an answer without asking the model
WEAK = 0.10  # below this nothing relevant was found
MAX_SEARCHES = 3
MAX_SOURCES = 8

PLAN_PROMPT = """You plan searches over Bank Negara Malaysia (BNM) policy documents.

Documents:
{documents}

Conversation so far:
{history}

New question: {question}

Return JSON with:
- "kind":
  - "single": the question asks one thing.
  - "several": the question compares documents or topics, or asks more than one thing.
  - "unrelated": only for subjects such as weather, sport or cooking. A question about a bank's or insurer's apps, systems, staff, suppliers, money or customers is never unrelated.
- "searches": for "single", ONE search. For "several", one search for each document or part, and each "query" covers only that part.
  - "query": a complete question that makes sense alone. Replace "it", "that" or "what about" using the conversation. Keep every detail and number. Do not add facts.

Example question: Who signs the travel form, and by when must the leave form be sent?
Example JSON: {{"kind": "several", "searches": [{{"query": "Who signs the travel form?"}}, {{"query": "By when must the leave form be sent?"}}]}}
"""

GRADE_PROMPT = """Check whether these policy paragraphs answer the question.
The question may use everyday words where the policy uses formal ones.

Question: {question}

Paragraphs:
{paragraphs}

Return JSON:
- "quote": the few words from the paragraphs that answer the question, or "" if there are none.
- "enough": true if the quote answers the question, false if the paragraphs are only about the same topic."""

REWRITE_PROMPT = """A search over Bank Negara Malaysia policy documents did not find the answer.

What the user wants to know: {question}
Searches already tried: {tried}
Closest headings found: {headings}

The user used everyday words. Guess the rule: write ONE sentence in English, at most 20 words, that a banking regulation
would contain if it answered the question. Name the specific control, role or process in formal terms, not the user's words.
Example: for "Can one person approve their own payments?" write "A financial institution must enforce segregation of duties and dual control for payment approval."
Do not repeat a search already tried and do not mention Bank Negara Malaysia.
Return JSON: {{"query": "..."}}"""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["single", "several", "unrelated"]},
        "searches": {
            "type": "array", "minItems": 1, "maxItems": MAX_SEARCHES,
            "items": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    "required": ["kind", "searches"],
}
GRADE_SCHEMA = {
    "type": "object", "properties": {"quote": {"type": "string"}, "enough": {"type": "boolean"}}, "required": ["quote", "enough"],
}
REWRITE_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


@dataclass
class Search:
    query: str
    documents: list[str]
    goal: str  # the query first planned, kept so that rewrites do not drift
    hits: list[Hit] = field(default_factory=list)
    tried: list[str] = field(default_factory=list)
    done: bool = False  # graded as good enough
    result: Result | None = None  # this part's answer


class State(TypedDict, total=False):
    question: str
    history: str
    doc_ids: list[str]
    in_scope: bool
    searches: list[Search]
    retries: int
    steps: Annotated[list[dict], operator.add]
    result: Any


def _step(node: str, title: str, detail: str, start: float, hits: list[Hit] | None = None) -> dict:
    step = {"node": node, "title": title, "detail": detail, "hits": hits or [], "seconds": time.time() - start}
    get_stream_writer()({"step": step})
    return step


def build_graph(retriever, llm):
    def route(state: State) -> dict:
        start = time.time()
        question, allowed = state["question"], state["doc_ids"]
        documents = "\n".join(f"- {d.id}: {d.title}. Covers {d.about}." for d in DOCS.values() if d.id in allowed)
        plan = llm.json("plan", PLAN_PROMPT.format(documents=documents, history=state["history"] or "(none)", question=question), PLAN_SCHEMA)
        in_scope = plan.get("kind") != "unrelated"
        planned = [s["query"].strip() for s in plan.get("searches", [])[:MAX_SEARCHES] if s.get("query", "").strip()]
        planned = [q for q in planned if _related(q, f"{question} {state['history']}")]
        # The user's own words beat a paraphrase, so the plan is only used to split or complete a question.
        if plan.get("kind") == "several" and len(planned) > 1 and _complete(planned, question):
            queries = planned
        elif state["history"] and planned and in_scope:
            queries = planned[:1]
        else:
            queries = [question]
        # Filtering on a guessed document hides the answer when the guess is wrong, so it must be named.
        searches = [Search(q, [d for d in named_documents(q) if d in allowed], q) for q in queries]
        detail = "\n".join(f"{s.query}  →  {', '.join(DOCS[d].short for d in s.documents) or 'all documents'}" for s in searches)
        title = "Planned the search" if in_scope else "Looks out of scope, checking the documents to be sure"
        return {"in_scope": in_scope, "searches": searches, "retries": 0, "steps": [_step("route", title, detail, start)]}

    def retrieve(state: State) -> dict:
        start = time.time()
        found = []
        for s in state["searches"]:
            if s.done:
                continue
            new = retriever.search(s.query, TOP_K, s.documents or _limit(state))
            s.hits = _best_of(s.hits, new)
            s.tried.append(s.query)
            found += new
        title = "Searched again" if state["retries"] else "Searched the policies"
        detail = "\n".join(s.tried[-1] for s in state["searches"] if not s.done)
        return {"searches": state["searches"], "steps": [_step("retrieve", title, detail, start, found)]}

    def grade(state: State) -> dict:
        start = time.time()
        notes = []
        for s in state["searches"]:
            if s.done:
                continue
            best = max((h.score for h in s.hits), default=0.0)
            # Low scores can also mean unusual wording, so the model gets a look before giving up.
            last_try = state["retries"] >= MAX_RETRIES
            if best >= STRONG and not state["retries"]:
                s.done, why = True, "strong match"
            elif best < WEAK and not (last_try and state["in_scope"]):
                why = "no close match"
            else:
                paragraphs = "\n\n".join(h.chunk.text for h in s.hits)
                verdict = llm.json("grade", GRADE_PROMPT.format(question=s.goal, paragraphs=paragraphs), GRADE_SCHEMA)
                s.done = bool(verdict.get("enough"))
                why = "the model judged it enough" if s.done else "the model judged it not enough"
                if not s.done and last_try and best >= WEAK:
                    s.done, why = True, "partial match, so the answer step decides"
            notes.append(f"{s.goal}: {why} (best score {best:.2f})")
        ok = all(s.done for s in state["searches"])
        title = "Evidence is good enough" if ok else "Evidence is too weak"
        return {"searches": state["searches"], "steps": [_step("grade", title, "\n".join(notes), start)]}

    def after_grade(state: State) -> str:
        if all(s.done for s in state["searches"]):
            return "answer"
        if state["in_scope"] and state["retries"] < MAX_RETRIES:
            return "rewrite"
        return "answer" if any(s.done for s in state["searches"]) else "refuse"

    def after_answer(state: State) -> str:
        complete = all(s.result for s in state["searches"])
        return END if complete or not state["in_scope"] or state["retries"] >= MAX_RETRIES else "rewrite"

    def rewrite(state: State) -> dict:
        start = time.time()
        for s in state["searches"]:
            if s.done:
                continue
            prompt = REWRITE_PROMPT.format(
                question=s.goal, tried="; ".join(s.tried), headings="; ".join(h.chunk.section for h in s.hits[:3])
            )
            query = (llm.json("rewrite", prompt, REWRITE_SCHEMA).get("query") or "").strip()
            s.query = query if query.isascii() and query else s.goal
            s.documents = []  # the first choice of document may have been the mistake
        detail = "\n".join(s.query for s in state["searches"] if not s.done)
        return {"searches": state["searches"], "retries": state["retries"] + 1,
                "steps": [_step("rewrite", "Rewrote the search", detail, start)]}

    def answer(state: State) -> dict:
        """Answer each part from its own sources: a small model mixes parts up when it sees them all at once."""
        start = time.time()
        write = get_stream_writer()
        parts = state["searches"]
        text, sources, cited = "", [], []
        for s in parts:
            heading = f"**{s.goal}**\n\n" if len(parts) > 1 else ""
            write({"token": ("\n\n" if text else "") + heading})
            if s.done and s.result is None:
                question = s.goal if len(parts) > 1 or s.goal == state["question"] else f"{s.goal}\n(Asked as: {state['question']})"
                s.result = write_answer(question, s.hits, llm, lambda t: write({"token": t}))
            else:
                write({"token": s.result.answer if s.result else NOT_FOUND})
            part = s.result or Result(NOT_FOUND, s.hits, [], True)
            offset = len(sources)
            numbered = re.sub(r"\[(\d+)\]", lambda m: f"[{int(m[1]) + offset}]", part.answer)
            text += ("\n\n" if text else "") + heading + numbered
            sources += part.sources
            cited += part.cited
            if part.refused:  # look again for this part only
                s.done, s.result = False, None
        answered = [s for s in parts if s.result]
        result = Result(text if answered else NOT_FOUND, sources, cited, not answered)
        title = "Wrote the answer with citations" if len(answered) == len(parts) else "The sources did not hold the full answer"
        return {"searches": parts, "result": result, "steps": [_step("answer", title, f"{len(cited)} sources cited", start)]}

    def refuse(state: State) -> dict:
        start = time.time()
        considered = _share_sources([s.hits for s in state["searches"]])
        return {"result": Result(NOT_FOUND, considered, [], True),
                "steps": [_step("refuse", "Refused instead of guessing", "No paragraph supports an answer", start)]}

    graph = StateGraph(State)
    for node in (route, retrieve, grade, rewrite, answer, refuse):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["answer", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("answer", after_answer, ["rewrite", END])
    graph.add_edge("refuse", END)
    return graph.compile()


def _limit(state: State) -> list[str] | None:
    """Only filter when the user has unticked some documents."""
    return None if len(state["doc_ids"]) == len(DOCS) else state["doc_ids"]


def _related(query: str, question: str) -> bool:
    """Drop planned searches that drifted away from what was asked."""
    words = set(tokenize(query))
    return len(words & set(tokenize(question))) >= max(1, len(words) / 3)


def _complete(queries: list[str], question: str) -> bool:
    """A plan that leaves out part of the question is worse than no plan."""
    asked = set(tokenize(question)) - {"compare", "difference", "differ", "between", "often", "long"}
    return len(asked & set(tokenize(" ".join(queries)))) >= 0.6 * len(asked)


def _best_of(old: list[Hit], new: list[Hit]) -> list[Hit]:
    """Keep the ranking of whichever search matched better, then fill up from the other."""
    top = lambda hits: max((h.score for h in hits), default=-1.0)  # noqa: E731
    first, second = (old, new) if top(old) > top(new) else (new, old)
    merged: dict[str, Hit] = {}
    for hit in [*first[:3], *second[:2], *first[3:], *second[2:]]:
        merged.setdefault(hit.chunk.id, hit)
    return list(merged.values())[:TOP_K]


def _share_sources(groups: list[list[Hit]]) -> list[Hit]:
    """Take turns between searches, so one half of a comparison cannot crowd out the other."""
    limit = TOP_K if len(groups) == 1 else MAX_SOURCES
    picked: dict[str, Hit] = {}
    for rank in range(TOP_K):
        for hits in groups:
            if rank < len(hits) and len(picked) < limit:
                picked.setdefault(hits[rank].chunk.id, hits[rank])
    return list(picked.values())


def run_agent(
    question: str, retriever, llm, doc_ids: list[str] | None = None, history: str = "",
    on_token: Callable[[str], None] | None = None, on_step: Callable[[dict], None] | None = None,
) -> Result:
    start = time.time()
    state: State = {"question": question, "history": history, "doc_ids": doc_ids or list(DOCS), "steps": []}
    final: State = {}
    for mode, event in build_graph(retriever, llm).stream(state, stream_mode=["custom", "values"]):
        if mode == "values":
            final = event
        elif "token" in event and on_token:
            on_token(event["token"])
        elif "step" in event and on_step:
            on_step(event["step"])
    result: Result = final["result"]
    result.steps, result.seconds = final["steps"], time.time() - start
    return result
