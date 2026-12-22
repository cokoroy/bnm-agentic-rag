"""Streamlit interface. Run with: uv run streamlit run app.py"""
from __future__ import annotations

import html
import os

import pandas as pd
import streamlit as st

from bnm_rag import embedder, library
from bnm_rag.agent import run_agent
from bnm_rag.answering import normal_rag, source_label
from bnm_rag.config import CLOUD_MODEL, CLOUD_PREFIX, DOCS, EMBED_MODEL, INDEX_DIR, LLM_MODEL
from bnm_rag.evaluation import RESULTS_FILE, RETRIEVAL_FILE, load_json, performance
from bnm_rag.llm import CloudLimitReached, make_llm
from bnm_rag.pages import page_image
from bnm_rag.retrieval import Retriever

AGENTIC, NORMAL, BOTH = "Agentic RAG", "Normal RAG", "Both, side by side"
LOCAL, CLOUD = "This computer", "Cloud"
REPO = "https://github.com/cokoroy/bnm-agentic-rag"
EXAMPLES = [
    "Within how many working days must a complex complaint be resolved?",
    "How long must network device logs be kept, and how often must a cyber drill be held?",
    "Is a password alone enough for staff logging in to our most important systems?",
    "What is the current overnight policy rate?",
]
ICONS = {"route": "🧭", "retrieve": "🔎", "grade": "⚖️", "rewrite": "✏️", "answer": "💬", "refuse": "🛑"}

st.set_page_config(page_title="BNM Compliance Assistant", page_icon="📘", layout="wide")


def uploads_allowed() -> bool:
    """Only when the page is served to this computer alone. The live site is public, so it stays read-only."""
    return st.get_option("server.address") in ("localhost", "127.0.0.1")


@st.cache_resource(show_spinner=False)
def load_library() -> None:
    library.load()


@st.cache_resource(show_spinner="Loading the search index and reranker...")
def retriever():
    return Retriever(library.index_dir() if uploads_allowed() else INDEX_DIR)


@st.cache_data(ttl=30)
def local_models() -> list[str]:
    return [m for m in embedder.ollama_models() if not m.startswith(EMBED_MODEL)]


cached_page_image = st.cache_data(max_entries=64)(page_image)


def show_step(step: dict, box) -> None:
    box.markdown(f"{ICONS.get(step['node'], '•')} **{step['title']}** · {step['seconds']:.1f}s")
    if step["detail"]:
        box.caption(html.escape(step["detail"], quote=False).replace("\n", "  \n"))
    if step["hits"]:
        rows = [{"Score": round(h.score, 2), "Source": source_label(h)} for h in step["hits"][:8]]
        box.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_sources(result, key: str) -> None:
    if not result.cited:
        return
    st.markdown("**Sources**")
    for n, hit in enumerate(result.sources, 1):
        if hit not in result.cited:
            continue
        chunk = hit.chunk
        with st.expander(f"[{n}] {source_label(hit)}"):
            st.caption(chunk.section)
            st.markdown(html.escape(chunk.text, quote=False).replace("\n", "  \n"))
            if chunk.doc_id in DOCS and st.toggle("Show the PDF page", key=f"{key}-{n}"):
                st.image(cached_page_image(chunk.doc_id, chunk.page, chunk.para, chunk.text))
            if chunk.doc_id in DOCS and DOCS[chunk.doc_id].url:  # uploaded files have no web address
                st.link_button("Open on bnm.gov.my", f"{DOCS[chunk.doc_id].url}#page={chunk.page}")


def show_result(result, key: str) -> None:
    (st.info if result.refused else st.markdown)(result.answer)
    st.caption(f"{result.seconds:.1f} seconds")
    show_sources(result, key)


def history_text(turns: list[dict]) -> str:
    lines = []
    for turn in turns[-2:]:
        results = turn["results"]
        answer = (results.get(AGENTIC) or results[NORMAL]).answer
        lines.append(f"User: {turn['question']}\nAssistant: {answer[:400]}")
    return "\n".join(lines)


def ask(question: str, mode: str, llm, doc_ids: list[str], history: str):
    """Run one mode, showing its steps and the answer as they happen."""
    label = "Agent steps" if mode == AGENTIC else "Search step"
    status = st.status(label, expanded=True)
    slot, tokens = st.empty(), []

    def on_token(token: str) -> None:
        tokens.append(token)
        slot.markdown("".join(tokens) + "▌")

    def on_step(step: dict) -> None:
        if step["node"] == "rewrite":  # a first attempt did not work out
            tokens.clear()
            slot.empty()
        show_step(step, status)

    if mode == AGENTIC:
        result = run_agent(question, retriever(), llm, doc_ids, history, on_token, on_step)
    else:
        result = normal_rag(question, retriever(), llm, doc_ids, on_token, on_step)
    status.update(label=f"{label}: {len(result.steps)}", state="complete", expanded=False)
    slot.markdown(result.answer)
    return result


def columns_for(modes: list[str]):
    return st.columns(len(modes), gap="large") if len(modes) > 1 else [st.container()]


def chat_tab(mode: str, llm, doc_ids: list[str]) -> None:
    turns = st.session_state.setdefault("turns", [])
    if not turns:
        st.write("Ask about the policies in the sidebar. Every answer names its paragraph and page.")
        for i, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example-{i}"):
                st.session_state.pending = example
                st.rerun()
    for i, turn in enumerate(turns):
        st.chat_message("user").write(turn["question"])
        with st.chat_message("assistant"):
            for column, (name, result) in zip(columns_for(list(turn["results"])), turn["results"].items()):
                with column:
                    if len(turn["results"]) > 1:
                        st.subheader(name)
                    with st.expander(f"Steps: {len(result.steps)}"):
                        for step in result.steps:
                            show_step(step, st)
                    show_result(result, f"{i}-{name}")

    question = st.session_state.pop("pending", None) or st.session_state.pop("typed", None)
    if not question:
        return
    st.chat_message("user").write(question)
    modes = [NORMAL, AGENTIC] if mode == BOTH else [mode]
    results = {}
    with st.chat_message("assistant"):
        for column, name in zip(columns_for(modes), modes):
            with column:
                if len(modes) > 1:
                    st.subheader(name)
                results[name] = ask(question, name, llm, doc_ids, history_text(turns))
    turns.append({"question": question, "results": results})
    st.rerun()


def percent(values: pd.Series) -> float:
    values = values.dropna()
    return 100 * values.astype(bool).mean() if len(values) else float("nan")


def where_it_ran(model: str) -> str:
    return f"{model} ({'cloud' if model == CLOUD_MODEL else 'local'})"


MODE_COLORS = {NORMAL: "#257de0", AGENTIC: "#f47230"}  # categorical slots 1 and 2, checked for colour blindness


def dumbbell(table: pd.DataFrame, field: str, title: str, fmt: str, order: list[str]):
    """Each model on its own row, with its normal and agentic results joined by a line."""
    import altair as alt

    y = alt.Y("Run:N", sort=order, title=None, scale=alt.Scale(domain=order), axis=alt.Axis(labelLimit=260, labelPadding=8))
    base = alt.Chart(table).encode(y=y)
    line = base.mark_rule(strokeWidth=2, color="#c3c3c3").encode(x=f"min({field}):Q", x2=f"max({field}):Q")
    # Equal results would hide one dot under the other, so each mode sits slightly above or below the line.
    dots = base.mark_circle(size=140, opacity=1, stroke="white", strokeWidth=2).encode(
        yOffset=alt.YOffset("Mode:N", sort=list(MODE_COLORS), scale=alt.Scale(domain=list(MODE_COLORS), range=[14, 30])),
        x=alt.X(f"{field}:Q", title=title, scale=alt.Scale(zero=True)),
        color=alt.Color("Mode:N", scale=alt.Scale(domain=list(MODE_COLORS), range=list(MODE_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Run", "Mode", alt.Tooltip(f"{field}:Q", format=fmt, title=title)],
    )
    return (line + dots).properties(height=alt.Step(44))


def performance_section(rows: pd.DataFrame, names: dict) -> None:
    st.subheader("Performance: every model and mode")
    table = performance(rows.to_dict("records"))
    table["Run"] = table["Model"].map(where_it_ran)
    table["Mode"] = table["Mode"].map(names)
    shared = table[table["Questions"].str.endswith("shared")]
    order = [where_it_ran(m) for m in sorted(table["Model"].unique(), key=lambda m: (m == CLOUD_MODEL, m != LLM_MODEL))]
    st.caption(f"The charts use the {shared['Questions'].iloc[0].split()[0]} held-out questions that every model answered in both modes. Hover a dot for its value.")
    st.altair_chart(dumbbell(shared, "Correct %", "Correct answers (%)", ".0f", order), use_container_width=True)
    st.altair_chart(dumbbell(shared, "Median seconds", "Median seconds per question (lower is faster)", ".1f", order), use_container_width=True)
    table = table.assign(order=table["Run"].map(order.index), mode_order=table["Mode"].map([NORMAL, AGENTIC].index))
    table = table.sort_values(["Questions", "order", "mode_order"], key=lambda c: c if c.name != "Questions" else c.str.startswith("all"))
    table["Questions"] = table["Questions"].map(lambda q: f"all {q.split()[1]}, local only" if q.startswith("all") else f"{q.split()[0]} held-out, every model")
    st.dataframe(
        table[["Questions", "Run", "Mode", "Correct %", "Right paragraph cited %", "Median seconds", "Slowest 10% from (s)",
               "Searches per question", "Retried %"]].rename(columns={"Run": "Model"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100) for c in ("Correct %", "Right paragraph cited %")},
    )
    st.caption(
        "Local times are on a laptop with a 4 GB graphics card, plugged in. Cloud times are on Groq's free plan and include its waits. "
        "Retried % is how often the agent rewrote a search. The rows for all questions only include models that answered all of them."
    )


def evaluation_tab() -> None:
    rows = pd.DataFrame(load_json(RESULTS_FILE))
    if rows.empty:
        st.info("No results yet. Run: uv run python scripts/evaluate.py")
        return
    tested = sorted(rows["model"].unique(), key=lambda m: m != LLM_MODEL)
    model = st.radio("Tested model", tested, horizontal=True, format_func=where_it_ran) if len(tested) > 1 else tested[0]
    every_model, total = rows, rows["id"].nunique()
    rows = rows[rows["model"] == model]
    names = {"normal": NORMAL, "agentic": AGENTIC}
    st.subheader("Normal against agentic")
    count = rows["id"].nunique()
    size = f"{count} questions" if count == total else f"The {count} held-out questions of {total}, to fit the free cloud limit"
    st.caption(f"{size}, model {model}. Answers are scored by fixed rules, not by another model.")
    if uploads_allowed() and library.changed():
        st.caption("These results were measured on the original five policies, not on the documents you changed.")
    summary = [
        {
            "Mode": names[mode], "Correct answers": percent(g["correct"]), "Right paragraphs found": percent(g["retrieved"]),
            "Right paragraphs cited": percent(g["cited"]), "Median seconds": g["seconds"].median(),
        }
        for mode, g in rows.groupby("mode", sort=False)
    ]
    bar = lambda label: st.column_config.ProgressColumn(label, format="%.0f%%", min_value=0, max_value=100)  # noqa: E731
    st.dataframe(
        pd.DataFrame(summary), hide_index=True, width="stretch",
        column_config={c: bar(c) for c in ("Correct answers", "Right paragraphs found", "Right paragraphs cited")}
        | {"Median seconds": st.column_config.NumberColumn(format="%.1f")},
    )
    performance_section(every_model, names)
    st.subheader("Correct answers by question type")
    by_type = rows.assign(mode=rows["mode"].map(names)).groupby(["type", "mode"], sort=False)["correct"].agg(["sum", "count"])
    by_type["score"] = by_type["sum"].astype(int).astype(str) + " of " + by_type["count"].astype(str)
    st.dataframe(by_type["score"].unstack().rename_axis("Question type").reset_index(), hide_index=True, width="stretch")
    names_split = {"tuning": "Used for tuning", "held-out": "Held out"}
    by_split = rows.assign(mode=rows["mode"].map(names), split=rows["split"].map(names_split)).groupby(["split", "mode"], sort=False)["correct"].agg(["sum", "count"])
    by_split["score"] = by_split["sum"].astype(int).astype(str) + " of " + by_split["count"].astype(str)
    st.dataframe(by_split["score"].unstack().rename_axis("Question set").reset_index(), hide_index=True, width="stretch")
    st.caption("Held-out questions were never used to change the system, so they are the fairer test.")
    if retrieval := load_json(RETRIEVAL_FILE):
        st.subheader("What each search step adds")
        labels = {"keyword": "Keyword only", "vector": "Meaning only", "hybrid": "Both, fused", "rerank": "Both, fused, then reranked"}
        table = [
            {"Search": labels[r["method"]], "Found in top 5": 100 * r["hit_rate"], "Rank score (MRR)": r["mrr"], "Seconds": r["seconds"]}
            for r in retrieval
        ]
        st.dataframe(
            pd.DataFrame(table), hide_index=True, width="stretch",
            column_config={"Found in top 5": bar("Found in top 5"), "Rank score (MRR)": st.column_config.NumberColumn(format="%.2f"),
                           "Seconds": st.column_config.NumberColumn(format="%.2f")},
        )
        st.caption(f"Measured on {retrieval[0]['questions']} questions that need one paragraph.")
    st.subheader("Every question")
    detail = rows.assign(mode=rows["mode"].map(names), path=rows["path"].map(" → ".join))
    st.dataframe(detail[["id", "type", "mode", "question", "answer", "correct", "retrieved", "cited", "seconds", "path"]], hide_index=True, width="stretch")


def documents_changed(messages: list[tuple[str, str]]) -> None:
    """Load the new index and start a new chat, so no old answer cites text that is gone."""
    retriever.clear()
    cached_page_image.clear()
    st.session_state.turns = []
    st.session_state.library_messages = messages
    st.rerun()


@st.dialog("Upload documents", width="medium")
def upload_dialog() -> None:
    files = st.file_uploader("Drag PDF files here, or browse", type="pdf", accept_multiple_files=True)
    st.caption(
        "The title, issue date and reference are read from each PDF. A newer version of a policy replaces the old one. "
        "The chat is cleared when the documents change."
    )
    if not st.button("Submit", type="primary", disabled=not files, width="stretch"):
        return
    messages = []
    with st.status("Reading and indexing...", expanded=True) as status:
        for n, file in enumerate(files, 1):
            status.update(label=f"File {n} of {len(files)}: {file.name}")
            line = st.empty()
            try:
                messages.append(("success", library.add(file.name, file.getvalue(), line.caption)))
            except library.NotAdded as reason:
                messages.append(("warning", f"{file.name} was not added: {reason}"))
            except ConnectionError:
                messages.append(("error", f"{file.name} was not added, because Ollama stopped responding. Start it and try again."))
    documents_changed(messages)


@st.dialog("Delete this document?")
def delete_dialog(doc_id: str) -> None:
    doc = DOCS[doc_id]
    st.write(f"**{doc.title}** will no longer be searched. The chat is also cleared.")
    st.caption("This is your uploaded file, so keep your own copy." if doc.uploaded else "This is one of the original five, so you can restore it later.")
    if st.button("Delete", type="primary", width="stretch"):
        library.remove(doc_id)
        documents_changed([("success", f"Deleted {doc.title}.")])


@st.dialog("Restore the original five?")
def reset_dialog() -> None:
    st.write("This removes every uploaded document and brings back the original five policies. The chat is also cleared.")
    if st.button("Restore", type="primary", width="stretch"):
        library.reset()
        documents_changed([("success", "The original five policies are back.")])


def document_list() -> list[str]:
    """The ticked documents, with the buttons to change the list when the app runs on this computer."""
    can_edit, ticked = uploads_allowed(), []
    st.markdown("**Documents**")
    if st.button("Upload documents", icon=":material/upload_file:", width="stretch", disabled=not can_edit,
                 help=None if can_edit else "Works only when you run the app on your own computer, because this page is public."):
        upload_dialog()
    rows = st.container(gap="xxsmall")
    for doc in list(DOCS.values()):
        about = ", ".join(filter(None, [doc.title, doc.reference, f"issued {doc.issued}" if doc.issued else "issue date not found"]))
        if can_edit:
            left, right = rows.columns([6, 1], vertical_alignment="center")
            if right.button("", icon=":material/delete:", key=f"delete-{doc.id}", type="tertiary", help=f"Delete {doc.title}", disabled=len(DOCS) == 1):
                delete_dialog(doc.id)
        else:
            left = rows
        if left.checkbox(doc.title, value=True, help=about):
            ticked.append(doc.id)
    if can_edit and library.changed() and st.button("Restore original five", width="stretch"):
        reset_dialog()
    return ticked


def sidebar() -> tuple[str, str | None, list[str], str]:
    """Returns the mode, the model (None when it cannot run), the documents and why it cannot run."""
    local, key, problem = local_models(), os.getenv("GROQ_API_KEY"), ""
    with st.sidebar:
        st.title("BNM Compliance Assistant")
        mode = st.radio("Mode", [AGENTIC, NORMAL, BOTH], help="Normal RAG searches once. Agentic RAG plans, checks and retries.")
        place = st.radio(
            "Run on", [LOCAL, CLOUD], index=0 if local or not key else 1, horizontal=True,
            help="This computer uses Ollama and is private. Cloud uses Groq and needs no graphics card.",
        )
        if place == LOCAL and not local:
            problem = (
                "The local model runs in Ollama on your own computer, and this page cannot find it. "
                f"To run it yourself, follow the [setup steps on GitHub]({REPO}#run-it-on-your-own-computer). "
                "If you already have, start Ollama and reload. Otherwise, choose **Cloud** in the sidebar."
            )
        elif place == CLOUD and not key:
            problem = (
                "The cloud model needs a free Groq key. Add a GROQ_API_KEY line to .streamlit/secrets.toml "
                f"([how to](https://console.groq.com)) and reload, or choose **{LOCAL}** in the sidebar."
            )
        models = [] if problem else local if place == LOCAL else [CLOUD_MODEL]
        model = st.selectbox("Model", models, index=models.index(LLM_MODEL) if LLM_MODEL in models else 0) if models else None
        doc_ids = document_list()
        if st.button("Clear chat", width="stretch"):
            st.session_state.turns = []
        privacy = "Runs fully on this computer." if place == LOCAL else "Your question and the paragraphs found are sent to the cloud model."
        st.caption(f"{privacy} Not legal advice: check the cited paragraph.")
    return mode, CLOUD_PREFIX + model if model and place == CLOUD else model, doc_ids, problem


try:  # Streamlit Cloud keeps the key in its secrets store
    if key := st.secrets.get("GROQ_API_KEY", ""):
        os.environ["GROQ_API_KEY"] = key
except st.errors.StreamlitSecretNotFoundError:
    pass
if uploads_allowed():
    load_library()
mode, model, doc_ids, problem = sidebar()
for kind, message in st.session_state.pop("library_messages", []):
    getattr(st, kind)(message)

# Not st.tabs: a chat box on the page makes Streamlit jump to the bottom, which hid the top of the results.
view = st.segmented_control("Page", ["Chat", "Evaluation"], default="Chat", label_visibility="collapsed")
if view == "Evaluation":
    evaluation_tab()
    st.stop()
if problem:
    st.info(problem)
    st.stop()
if not doc_ids:
    st.warning("Tick at least one document in the sidebar.")
    st.stop()
typed = st.chat_input("Ask about a BNM policy")
if typed:
    st.session_state.typed = typed
try:
    chat_tab(mode, make_llm(model), doc_ids)
except CloudLimitReached:
    st.warning("The free cloud limit is used up for now. Wait a minute and ask again. If that fails, the daily limit is reached.")
