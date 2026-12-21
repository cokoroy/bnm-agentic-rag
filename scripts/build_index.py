"""Read the PDFs, split them into paragraphs and build the search index."""
import time

from bnm_rag.reranker import Reranker
from bnm_rag.retrieval import build_index

if __name__ == "__main__":
    start = time.time()
    count = build_index()
    Reranker()  # downloads the reranker on first run
    print(f"Done: {count} chunks in {time.time() - start:.0f}s")
