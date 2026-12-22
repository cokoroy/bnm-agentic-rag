"""Hybrid retrieval: meaning search + keyword search, fused, then reranked."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_document
from .config import CANDIDATES, DOCS, INDEX_DIR, TOP_K, PolicyDoc
from .embedder import backend, embed, release

CHUNKS_FILE = INDEX_DIR / "chunks.json"
COLLECTION = "bnm_policies"
STOPWORDS = set(
    "a an and are as at be by do does for from has have how in is it its of on or that the this to was what when "
    "where which who will with must shall should may any such can say says said".split()
)


@dataclass
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


ALIASES = {
    "rmit": r"\brmit\b|risk management in technology",
    "ekyc": r"\be-?kyc\b",
    "outsourcing": r"\boutsourcing\b",
    "complaints": r"\bcomplaints?\b",
    "ftfc": r"\bftfc\b|fair treatment",
}


def name_pattern(doc: PolicyDoc) -> str:
    """How a question may name a document. Uploaded ones go by their short name or full title."""
    names = {doc.short.lower(), re.sub(r"\s*\([^)]*\)", "", doc.title).lower()}
    return ALIASES.get(doc.id) or "|".join(rf"(?<!\w){re.escape(n)}(?!\w)" for n in sorted(names) if n)


def named_documents(text: str) -> list[str]:
    return [d.id for d in DOCS.values() if re.search(name_pattern(d), text.lower())]


def named_paragraphs(query: str) -> tuple[str, list[str]] | None:
    """Spot questions such as "What does RMiT 10.10 say?", which need a lookup, not a similarity search."""
    text = query.lower()
    number = re.search(r"\b(\d{1,2}\.\d{1,2})\b(?!\s*%)", text)
    docs = named_documents(text)
    if number and docs:
        return number[1], docs
    return None


class KeywordIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        keep = (i for i in ranked if scores[i] > 0 and (not doc_ids or self.chunks[i].doc_id in doc_ids))
        return [self.chunks[i].id for _, i in zip(range(k), keep)]


def fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: rewards chunks that rank well in more than one search."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking):
            scores[id_] = scores.get(id_, 0.0) + 1 / (k + rank + 1)
    return sorted(scores, key=lambda id_: -scores[id_])


def final_order(reranked: list[str], vector: list[str]) -> list[str]:
    """The reranker is sharp on formal wording but weak on everyday wording, so it shares the vote."""
    return fuse([reranked, vector], k=5)


def open_collection(folder: Path = INDEX_DIR):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(str(folder / "chroma"), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)


def embed_chunks(chunks: list[Chunk], progress=print) -> list[list[float]]:
    vectors: list[list[float]] = []
    size = 4 if backend() == "onnx" else 32  # small batches keep memory low on the live server
    for i in range(0, len(chunks), size):
        vectors += embed([c.search_text for c in chunks[i : i + size]], on_gpu=True)
        progress(f"Indexed {len(vectors)} of {len(chunks)} chunks")
    release()
    return vectors


def build_index(progress=print) -> int:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [c for doc in DOCS.values() for c in chunk_document(doc)]
    vectors = embed_chunks(chunks, progress)
    collection = open_collection()
    if old := collection.get(include=[])["ids"]:
        collection.delete(ids=old)
    collection.add(ids=[c.id for c in chunks], embeddings=vectors, metadatas=[{"doc_id": c.doc_id} for c in chunks])
    CHUNKS_FILE.write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8")
    return len(chunks)


class Retriever:
    def __init__(self, folder: Path = INDEX_DIR, reranker=None) -> None:
        chunks_file = folder / "chunks.json"
        if not chunks_file.exists():
            raise FileNotFoundError("The index has not been built yet. Run: uv run python scripts/build_index.py")
        from .reranker import Reranker

        chunks = [Chunk(**c) for c in json.loads(chunks_file.read_text(encoding="utf-8"))]
        self.chunks = {c.id: c for c in chunks}
        self.keywords = KeywordIndex(chunks)
        self.vectors = open_collection(folder)
        self.reranker = reranker or Reranker()

    def vector_ids(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[str]:
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        return self.vectors.query(query_embeddings=embed([query]), n_results=k, where=where, include=[])["ids"][0]

    def search(self, query: str, k: int = TOP_K, doc_ids: list[str] | None = None, method: str = "rerank") -> list[Hit]:
        """method is "vector", "keyword", "hybrid" or "rerank", so each step can be measured."""
        vector: list[str] = []
        if method == "vector":
            ids = self.vector_ids(query, k, doc_ids)
        elif method == "keyword":
            ids = self.keywords.search(query, k, doc_ids)
        else:
            vector = self.vector_ids(query, CANDIDATES, doc_ids)
            ids = fuse([vector, self.keywords.search(query, CANDIDATES, doc_ids)])
        if method != "rerank":
            return [Hit(self.chunks[i], 0.0) for i in ids[:k]]
        pool = [self.chunks[i] for i in ids[:CANDIDATES]]
        scores = self.reranker.score(query, [c.search_text for c in pool])
        by_id = {c.id: Hit(c, s) for c, s in zip(pool, scores)}
        reranked = sorted(by_id, key=lambda i: -by_id[i].score)
        hits = [by_id[i] for i in final_order(reranked, vector) if i in by_id]
        if named := named_paragraphs(query):
            number, docs = named
            exact = [Hit(c, 1.0) for c in self.chunks.values()
                     if c.para == number and c.doc_id in docs and (not doc_ids or c.doc_id in doc_ids)]
            ids_exact = {h.chunk.id for h in exact}
            hits = exact + [h for h in hits if h.chunk.id not in ids_exact]
        return hits[:k]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
