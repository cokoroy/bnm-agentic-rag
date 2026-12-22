"""Cross-encoder reranker (bge) on CPU through ONNX, so the GPU stays free for the LLM."""
from __future__ import annotations

import os

import numpy as np

from .config import MODEL_DIR, RERANK_FILE, RERANK_REPO

MAX_TOKENS = 512


def local_file(name: str, repo: str = RERANK_REPO, folder=MODEL_DIR) -> str:
    """Download once, then run fully offline."""
    path = folder / name
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo, name, local_dir=folder)
    return str(path)


class Reranker:
    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model, vocab = local_file(RERANK_FILE), local_file("tokenizer.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
        options.enable_cpu_mem_arena = False  # keeps memory low on small servers
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(vocab)
        self.tokenizer.enable_truncation(MAX_TOKENS, strategy="only_second")
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def score(self, query: str, texts: list[str], batch_size: int = 8) -> list[float]:
        """Relevance of each text to the query, from 0 to 1."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths pad less
        scores = [0.0] * len(texts)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            encoded = self.tokenizer.encode_batch([(query, texts[i]) for i in batch])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            }
            logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0].reshape(-1)
            for i, logit in zip(batch, logits):
                scores[i] = float(1 / (1 + np.exp(-logit)))
        return scores
