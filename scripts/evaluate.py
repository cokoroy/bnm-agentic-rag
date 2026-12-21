"""Run the test set. Results are saved after every question, so a stopped run can resume.

    uv run python scripts/evaluate.py                    # both modes, whole set
    uv run python scripts/evaluate.py --only S01 S02     # rerun some questions
    uv run python scripts/evaluate.py --retrieval        # compare search methods, no LLM
    uv run python scripts/evaluate.py --cloud --split held-out --pause 60   # cloud model within free limits
"""
import argparse
import json
import os
import sys
import time
import tomllib

from bnm_rag.agent import run_agent
from bnm_rag.answering import normal_rag
from bnm_rag.config import CLOUD_MODEL, CLOUD_PREFIX, ROOT, TOP_K
from bnm_rag.evaluation import RESULTS_FILE, RETRIEVAL_FILE, covers, load_json, load_questions, score
from bnm_rag.config import LLM_MODEL
from bnm_rag.llm import CloudLimitReached, make_llm
from bnm_rag.retrieval import get_retriever


def save(path, rows):
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


def compare_retrieval(questions):
    retriever, rows = get_retriever(), []
    for method in ("keyword", "vector", "hybrid", "rerank"):
        found, rank_sum, seconds, n = 0, 0.0, 0.0, 0
        for q in questions:
            if len(q["evidence"]) != 1 or q.get("history"):
                continue  # single-fact questions only, so one search can be judged on its own
            start = time.time()
            hits = retriever.search(q["question"], TOP_K, method=method)
            seconds += time.time() - start
            rank = next((i for i, h in enumerate(hits, 1) if covers(q["evidence"], [h.chunk])), 0)
            found, rank_sum, n = found + bool(rank), rank_sum + (1 / rank if rank else 0), n + 1
        rows.append({"method": method, "questions": n, "hit_rate": found / n, "mrr": rank_sum / n, "seconds": seconds / n})
        print(f"{method:8}  hit@{TOP_K} {found}/{n}  MRR {rank_sum / n:.2f}  {seconds / n:.2f}s", flush=True)
    save(RETRIEVAL_FILE, rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["normal", "agentic", "both"], default="both")
    parser.add_argument("--only", nargs="*", help="question ids to run again")
    parser.add_argument("--fresh", action="store_true", help="replace saved results for this model")
    parser.add_argument("--retrieval", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--cloud", action="store_true", help="use the cloud model")
    parser.add_argument("--split", choices=["tuning", "held-out"], help="only this part of the test set")
    parser.add_argument("--pause", type=float, default=0, help="seconds to wait between questions, for per-minute limits")
    args = parser.parse_args()
    if args.cloud:
        args.model = CLOUD_PREFIX + CLOUD_MODEL
        secrets = ROOT / ".streamlit" / "secrets.toml"
        if secrets.exists():
            os.environ.setdefault("GROQ_API_KEY", tomllib.loads(secrets.read_text(encoding="utf-8")).get("GROQ_API_KEY", "").strip())

    questions = [q for q in load_questions() if not args.split or q.get("split", "tuning") == args.split]
    if args.retrieval:
        return compare_retrieval(questions)
    retriever, llm = get_retriever(), make_llm(args.model or LLM_MODEL)
    same = lambda r, q, mode: (r["id"], r["mode"], r["model"]) == (q["id"], mode, llm.model)  # noqa: E731
    rows = load_json(RESULTS_FILE)
    if args.fresh:
        rows = [r for r in rows if r["model"] != llm.model or args.mode not in ("both", r["mode"])]
    if not args.cloud:
        llm.json("warm-up", "Say ok", {"type": "object", "properties": {"ok": {"type": "boolean"}}})
    for mode in ["normal", "agentic"] if args.mode == "both" else [args.mode]:
        for q in questions:
            if args.only and q["id"] not in args.only:
                continue
            if not args.only and any(same(r, q, mode) for r in rows):
                continue
            try:
                if mode == "normal":
                    result = normal_rag(q["question"], retriever, llm)
                else:
                    result = run_agent(q["question"], retriever, llm, history=q.get("history", ""))
            except CloudLimitReached:
                sys.exit(f"Cloud limit reached at {mode} {q['id']}. Results are saved. Run the same command later to continue.")
            row = {"mode": mode, "model": llm.model, **score(q, result)}
            rows = [r for r in rows if not same(r, q, mode)] + [row]
            save(RESULTS_FILE, rows)
            marks = " ".join(f"{k}={'-' if row[k] is None else 'yes' if row[k] else 'NO'}" for k in ("retrieved", "correct", "cited"))
            print(f"{mode:8} {q['id']} {marks} {row['seconds']}s {'>'.join(row['path'])}", flush=True)
            time.sleep(args.pause)
    for mode in ("normal", "agentic"):
        done = [r for r in rows if r["mode"] == mode and r["model"] == llm.model]
        if done:
            print(f"{mode}: {sum(r['correct'] for r in done)}/{len(done)} correct")


if __name__ == "__main__":
    main()
