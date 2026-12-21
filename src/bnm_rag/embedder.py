"""bge-m3 vectors, from Ollama when it is there and from ONNX when it is not."""
from __future__ import annotations

import os
from functools import lru_cache

import ollama

from .config import EMBED_BACKEND, EMBED_FILE, EMBED_MODEL, EMBED_REPO, MODEL_DIR, OLLAMA_HOST

MAX_TOKENS = 1024


def ollama_models() -> list[str]:
    """Installed models, or an empty list when Ollama is not running."""
    try:
        return [m.model for m in ollama.Client(host=OLLAMA_HOST, timeout=3).list().models]
    except Exception:  # not installed, not running or not reachable
        return []


@lru_cache(maxsize=1)
def backend() -> str:
    if EMBED_BACKEND != "auto":
        return EMBED_BACKEND
    return "ollama" if any(m.startswith(EMBED_MODEL) for m in ollama_models()) else "onnx"


class OnnxEmbedder:
    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from .reranker import local_file

        folder = MODEL_DIR / "bge-m3"
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        options.enable_cpu_mem_arena = False  # keeps memory low on small servers
        self.session = ort.InferenceSession(local_file(EMBED_FILE, EMBED_REPO, folder), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(local_file("tokenizer.json", EMBED_REPO, folder))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        encoded = self.tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
        }
        first_token = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][:, 0]
        return (first_token / np.linalg.norm(first_token, axis=1, keepdims=True)).tolist()


@lru_cache(maxsize=1)
def _onnx() -> OnnxEmbedder:
    return OnnxEmbedder()


def embed(texts: list[str], on_gpu: bool = False) -> list[list[float]]:
    """Queries are embedded on the CPU so the LLM is not pushed out of a small GPU."""
    if backend() == "onnx":
        return _onnx().embed(texts)
    options = {"num_gpu": 99 if on_gpu else 0}
    client = ollama.Client(host=OLLAMA_HOST)
    return client.embed(model=EMBED_MODEL, input=texts, options=options, keep_alive="30m").embeddings


def release() -> None:
    """Free the graphics card after a large indexing job."""
    if backend() == "ollama":
        ollama.Client(host=OLLAMA_HOST).embed(model=EMBED_MODEL, input="", keep_alive=0)
