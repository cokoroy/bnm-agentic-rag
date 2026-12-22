# BNM Compliance Assistant (agentic RAG)

Ask questions about five public Bank Negara Malaysia (BNM) policy documents and get short answers that cite the paragraph and page. By default it runs fully on your own computer: no API key, and no question leaves the machine. It can also use a cloud model, which is how the live version runs.

**Live version:** https://bnm-assistant.streamlit.app (uses a cloud model, and takes a minute to wake up if nobody has visited for 12 hours)

You can switch between **normal RAG** (one search, one answer) and **agentic RAG** (plan, search, check, retry, answer or refuse), or run both side by side.

## Run it on your own computer

No account or key is needed. The model runs in Ollama on your machine.

**You need**

| | |
|---|---|
| Software | [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download). uv installs Python 3.12 for you |
| Disk space | About 5 GB: Qwen3 4B 2.5 GB, bge-m3 1.2 GB, reranker 0.3 GB, Python packages 0.7 GB |
| Memory | Built on a laptop with 14 GB. Close other large apps if you have less than 16 GB |
| Graphics card | 4 GB of video memory or more is recommended. Without one it runs on the processor, which is slower |

**Windows**

```powershell
git clone https://github.com/cokoroy/bnm-agentic-rag.git
cd bnm-agentic-rag
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File run.ps1
```

**Mac and Linux** (the same steps as commands, not yet tested on these systems)

```bash
git clone https://github.com/cokoroy/bnm-agentic-rag.git
cd bnm-agentic-rag
uv sync
ollama pull qwen3:4b-instruct
ollama pull bge-m3
uv run streamlit run app.py --server.address localhost --server.port 8599
```

Then open http://localhost:8599. The setup only downloads things: the search index is already in the repository. The first question is slow because the models have to load.

**If something goes wrong**

- *"This page cannot find it"*: Ollama is not running. Start the Ollama app and reload.
- *Slow answers on a laptop*: plug in the charger. On battery the graphics card slows down several times.
- *Graphics card errors*: set `BNM_NUM_GPU=0` to use the processor only.

## Add, replace or delete policies

**Upload documents** in the sidebar takes one or more PDFs. The title, issue date, reference and topics are read from each file, and only that file is indexed.

- A newer version of a policy (same reference or title) replaces the old one. An older or identical one is refused, and an exposure draft is kept as a separate document.
- The bin icon deletes a document. **Restore original five** undoes every change.
- Changes are kept in `data/library`, apart from the five policies above, so the test results stay valid.
- It works best with BNM's numbered layout. Other PDFs are cited by page, and scanned PDFs are refused.

The live version has no login, so every visitor shares the same documents, and changes there are lost when it restarts. Indexing is also slower there, because it has no graphics card. A real deployment would need an admin login and permanent storage.

## Cloud version

**Run on** in the sidebar switches between this computer and the cloud. The search, prompts and agent loop stay the same. On the live version only Cloud works, because its server has no Ollama.

| | On your computer | Live version |
|---|---|---|
| Language model | Qwen3 4B in Ollama | gpt-oss-120b on Groq's free plan |
| Meaning search | bge-m3 in Ollama | the same bge-m3, as a compressed ONNX file |
| Where questions go | Nowhere | To Groq, with the paragraphs found |

To use the cloud model on your computer, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add a free key from [console.groq.com](https://console.groq.com).

To deploy on [Streamlit Community Cloud](https://share.streamlit.io): choose this repository, set the main file to `app.py`, pick Python 3.12 under Advanced settings, and paste the same `GROQ_API_KEY` line into Secrets. The first start downloads about 900 MB of search models, so it takes a few minutes.

Groq's free plan allows 10 requests a minute and 100 a day per chat model (checked on 21 December 2026), and an agentic question uses about 2 to 7. The app says so when the limit is reached.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Route<br/>complete or split the question]
    R --> S[Retrieve<br/>meaning + keyword search, rerank]
    S --> G{Grade<br/>is the evidence good enough?}
    G -- yes --> A[Answer<br/>with citations]
    G -- no, up to 2 times --> W[Rewrite<br/>guess the formal rule]
    W --> S
    G -- still no --> N[Say it was not found]
    A -- sources did not hold the answer --> W
```

Normal RAG uses the same search and the same answer prompt, without the route, grade and rewrite steps. The comparison therefore measures the agent loop and nothing else.

| Part | Tool | Why |
|---|---|---|
| Reading PDFs | PyMuPDF | Gives text positions, so each paragraph keeps its number and page |
| Meaning search | bge-m3 in Ollama, stored in ChromaDB | Matches everyday words to formal ones |
| Keyword search | BM25 | Catches exact terms and paragraph numbers |
| Reranking | bge-reranker-base, compressed, on the CPU | Reads question and paragraph together, and its score tells the agent how good the evidence is |
| Agent loop | LangGraph | Makes the steps and the retry limit explicit |
| Language model | Qwen3 4B (instruct) in Ollama | The strongest model tested that fits a 4 GB graphics card |
| Interface | Streamlit | Chat, live agent steps, cited PDF pages and test results |

### Design decisions

- **One chunk per numbered paragraph.** BNM policies are numbered, so the paragraph is the natural unit and an exact citation comes for free. Long paragraphs split at (a), (b), (c), and each part repeats the opening line. Footnotes are kept apart, because they were mixing into the rules above them.
- **The evidence decides, not the model.** The planner can call a question unrelated, but the agent still searches once before refusing.
- **The user's own words come first.** Early tests showed the model changing the meaning when it reworded a question. It now rewrites only to split a question, to complete a follow-up, or after a failed search.
- **A failed search is retried with a guess at the rule.** For "Is a password alone enough?" the model writes the sentence a regulation would contain, "must require multi-factor authentication", and searches for that. The match is then judged against the original question, because a guess is not proof.
- **Each part of a question is answered from its own sources.** A small model mixes the parts up when it sees all the sources at once.
- **A document filter only when the user names the document.** A guessed filter hides the answer when the guess is wrong.
- **Fewer model calls.** A strong reranker score skips the model's grading step, so easy questions need two calls.

## Testing

```powershell
uv run pytest
uv run python scripts/evaluate.py
uv run python scripts/evaluate.py --retrieval
uv run python scripts/evaluate.py --cloud --split held-out --pause 60
```

- **pytest** checks the chunking against the real PDFs, the search logic, every branch of the agent and the answer key itself: each expected fact must really be in the paragraph named. It takes a few seconds and needs no model.
- **evaluate.py** asks both modes the 63 questions in [eval/questions.yaml](eval/questions.yaml) and scores three things with fixed rules: was the right paragraph found, does the answer contain the right facts, and is the right paragraph cited. Results show in the app's Evaluation tab.
- The questions cover direct wording, everyday wording, several facts at once, follow-ups and questions the documents cannot answer. 49 were used for tuning. 14 were **held out** and never used to change the system.

### Results (63 questions, Qwen3 4B)

| | Normal RAG | Agentic RAG |
|---|---|---|
| Correct answers | 54 of 63 (86%) | **60 of 63 (95%)** |
| Correct on the 14 held-out questions | 11 | **14** |
| Questions that need several facts | 9 of 15 | **14 of 15** |
| Right paragraph cited (52 answerable questions) | 42 | **48** |
| Unanswerable questions refused | 11 of 11 | 11 of 11 |
| Median time on a laptop with a 4 GB graphics card | **9.4 s** | 14.1 s |

The gain comes almost entirely from questions that need several facts. On direct questions the two modes tie, and normal RAG is faster.

**Local and cloud models on the same 14 held-out questions**

| Model | Normal RAG | Agentic RAG | Median time, agentic |
|---|---|---|---|
| Qwen3 4B, on a laptop | 11 of 14 | 14 of 14 | 23.0 s |
| gpt-oss-120b, on Groq | 11 of 14 | 14 of 14 | 5.9 s |
| Qwen2.5 3B, on a laptop | 8 of 14 | 8 of 14 | 17.8 s |

The cloud model ran only these 14 questions, because all 63 would take about three days of Groq's free quota. It is much faster, but it scored no better here: the small local model already gets these right.

**The model matters.** With the smaller Qwen2.5 3B the agent scored 48 of 63 and normal RAG scored 49. An agent loop only helps when the model can plan and judge well enough.

**Limits.** The held-out set is small, so treat 14 of 14 as a good sign and not as proof. The agent still misses three questions: E04, E07 and H08.

Search methods, on the 31 questions that need one paragraph:

| Search | Right paragraph in top 5 | Rank score (MRR) | Time |
|---|---|---|---|
| Keyword only | 19 of 31 | 0.53 | under 0.01 s |
| Meaning only | 29 of 31 | 0.87 | 0.43 s |
| Both, fused | 29 of 31 | 0.72 | 0.37 s |
| Both, fused, then reranked | **30 of 31** | **0.89** | 2.61 s |

## Project layout

```
app.py                  Streamlit interface
setup.ps1               one-command setup
run.ps1                 starts the app
data/pdfs/              the five BNM policy PDFs
eval/questions.yaml     test questions with expected facts and paragraphs
scripts/                build_index.py, evaluate.py
src/bnm_rag/
  chunking.py           PDF to numbered paragraphs
  library.py            upload, replace, delete and restore policies
  retrieval.py          hybrid search
  reranker.py           bge reranker
  agent.py              the LangGraph loop
  answering.py          answer prompt, citations, normal RAG
  evaluation.py         scoring rules
tests/
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `BNM_LLM` | `qwen3:4b-instruct` | Any chat model installed in Ollama |
| `BNM_NUM_GPU` | `99` | `0` runs the model on the CPU |
| `GROQ_API_KEY` | none | Turns on the cloud model |
| `BNM_CLOUD_LLM` | `openai/gpt-oss-120b` | Cloud model name |
| `BNM_CLOUD_URL` | Groq | Any service that copies the OpenAI API |
| `OLLAMA_HOST_URL` | `http://127.0.0.1:11434` | Where Ollama runs |

## Documents

| Document | Issued | Reference |
|---|---|---|
| [Risk Management in Technology](https://www.bnm.gov.my/documents/20124/938039/pd-rmit-sep26.pdf) | 25 September 2026 | BNM/RH/PD 028-98 |
| [Electronic Know-Your-Customer](https://www.bnm.gov.my/media/p2klcd44/pd_ekyc-apr2024.pdf) | 15 April 2024 | BNM/RH/PD 030-16 |
| [Outsourcing](https://www.bnm.gov.my/media/y35ai0je/pd_outsourcing_20191023.pdf) | 23 October 2019 | BNM/RH/PD 028-93 |
| [Complaints Handling](https://www.bnm.gov.my/media/cjgjkgjt/pd_complaints_handling.pdf) | 28 March 2025 | BNM/RH/PD 028-137 |
| [Fair Treatment of Financial Consumers](https://www.bnm.gov.my/media/or4ffyyv/pd-ftfc-mar24.pdf) | 27 March 2024 | BNM/RH/PD 028-103 |

This is a prototype, not legal advice. Check the cited paragraph before acting on an answer.
