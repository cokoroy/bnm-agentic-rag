"""The whole page, run by Streamlit's own test tool, with no model needed."""
import pytest
from streamlit.testing.v1 import AppTest

from bnm_rag import config, embedder
from bnm_rag.config import ROOT


def page(monkeypatch, models, key=""):
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.setattr(config, "LIBRARY_DIR", ROOT / "data" / "no-library")  # ignore documents changed on this computer
    monkeypatch.setattr(embedder, "ollama_models", lambda: models)
    monkeypatch.setenv("GROQ_API_KEY", key) if key else monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.chdir(ROOT)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def run_on(app):
    return next(r for r in app.sidebar.radio if r.label == "Run on")


def test_laptop_with_ollama_starts_on_this_computer(monkeypatch):
    app = page(monkeypatch, ["qwen3:4b-instruct", "bge-m3:latest"], key="k")
    assert not app.exception
    assert run_on(app).value == "This computer"
    assert app.sidebar.selectbox[0].options == ["qwen3:4b-instruct"]


def test_cloud_choice_shows_the_cloud_model_and_says_where_questions_go(monkeypatch):
    app = page(monkeypatch, ["qwen3:4b-instruct"], key="k")
    run_on(app).set_value("Cloud").run()
    assert app.sidebar.selectbox[0].options == ["openai/gpt-oss-120b"]
    assert any("sent to" in c.value for c in app.sidebar.caption)


def test_live_link_starts_on_cloud_and_explains_local(monkeypatch):
    app = page(monkeypatch, [], key="k")
    assert run_on(app).value == "Cloud"
    run_on(app).set_value("This computer").run()
    assert not app.exception
    assert any("Ollama" in i.value and "github.com/cokoroy" in i.value for i in app.info)


def test_cloud_without_a_key_explains_how_to_add_one(monkeypatch):
    app = page(monkeypatch, ["qwen3:4b-instruct"])
    run_on(app).set_value("Cloud").run()
    assert any("GROQ_API_KEY" in i.value for i in app.info)


def test_evaluation_page_has_no_chat_box_so_it_opens_at_the_top(monkeypatch):
    app = page(monkeypatch, ["qwen3:4b-instruct"], key="k")
    assert app.chat_input
    app.button_group[0].set_value("Evaluation").run()
    assert not app.exception
    assert not app.chat_input
    assert any("every model and mode" in s.value for s in app.subheader)


def test_every_document_can_be_deleted_and_uploads_are_offered(monkeypatch):
    app = page(monkeypatch, [], key="k")
    assert not next(b for b in app.sidebar.button if b.label == "Upload documents").disabled
    assert len([b for b in app.sidebar.button if (b.key or "").startswith("delete-")]) == 5
