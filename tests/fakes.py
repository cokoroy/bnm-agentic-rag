"""Stand-ins for the model and the index, so the control flow is tested in milliseconds."""
from bnm_rag.chunking import Chunk
from bnm_rag.retrieval import Hit


def make_hit(doc="complaints", para="11.6", score=0.99, text="Decide within 20 working days.", page=11):
    chunk = Chunk(f"{doc}-{para}", doc, doc.title(), "11 Responsiveness", para, "S", page, page, text)
    return Hit(chunk, score)


class FakeLLM:
    def __init__(self, plans=None, answer="Within 20 working days [1].", judge=True, rewrites=None):
        self.plans, self.answer, self.judge = plans, answer, judge
        self.rewrites = list(rewrites or [])
        self.calls = []

    def json(self, task, prompt, schema):
        self.calls.append(task)
        if task == "plan":
            return self.plans
        if task == "grade":
            return {"enough": self.judge}
        if task == "rewrite":
            return {"query": self.rewrites.pop(0) if self.rewrites else "another query"}
        raise AssertionError(task)

    def stream(self, prompt):
        self.calls.append("answer")
        self.last_prompt = prompt
        for word in self.answer.split(" "):
            yield word + " "


class FakeRetriever:
    def __init__(self, results):
        """results maps a query to its hits. Anything else finds nothing useful."""
        self.results, self.searches = results, []

    def search(self, query, k=5, doc_ids=None, method="rerank"):
        self.searches.append((query, tuple(doc_ids or ())))
        return self.results.get(query, [make_hit(doc="ftfc", para="1.1", score=0.01, text="Unrelated.")])[:k]


def plan(*queries, docs=("complaints",), in_scope=True):
    kind = "unrelated" if not in_scope else "several" if len(queries) > 1 else "single"
    return {"kind": kind, "searches": [{"query": q, "documents": list(docs)} for q in queries]}
