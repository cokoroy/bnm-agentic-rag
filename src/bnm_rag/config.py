"""Paths, model names and the registry of policy documents."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "data" / "index"
MODEL_DIR = ROOT / "data" / "models"  # downloaded on first use
EVAL_DIR = ROOT / "eval"
LIBRARY_DIR = ROOT / "data" / "library"  # documents changed in the app, kept apart from the tested five

OLLAMA_HOST = os.getenv("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("BNM_LLM", "qwen3:4b-instruct")
# Used only when GROQ_API_KEY is set. Any service that copies the OpenAI API works.
CLOUD_MODEL = os.getenv("BNM_CLOUD_LLM", "openai/gpt-oss-120b")
CLOUD_URL = os.getenv("BNM_CLOUD_URL", "https://api.groq.com/openai/v1")
CLOUD_PREFIX = "cloud:"
EMBED_MODEL = os.getenv("BNM_EMBED", "bge-m3")
# The same bge-m3 model without Ollama, for servers. BNM_EMBED_BACKEND can be auto, ollama or onnx.
EMBED_BACKEND = os.getenv("BNM_EMBED_BACKEND", "auto")
EMBED_REPO, EMBED_FILE = "Xenova/bge-m3", "onnx/model_quantized.onnx"
RERANK_REPO = os.getenv("BNM_RERANK_REPO", "Xenova/bge-reranker-base")
RERANK_FILE = os.getenv("BNM_RERANK_FILE", "onnx/model_quantized.onnx")

CANDIDATES = 20  # chunks taken from each of vector and keyword search
TOP_K = 5  # chunks given to the model
MAX_RETRIES = 2


@dataclass(frozen=True)
class PolicyDoc:
    id: str
    title: str
    short: str
    issued: str
    reference: str
    filename: str
    url: str
    about: str
    uploaded: bool = False

    @property
    def path(self) -> Path:
        return (LIBRARY_DIR / "pdfs" if self.uploaded else PDF_DIR) / self.filename


DOCS: dict[str, PolicyDoc] = {
    d.id: d
    for d in [
        PolicyDoc(
            "rmit", "Risk Management in Technology", "RMiT", "25 September 2026", "BNM/RH/PD 028-98",
            "rmit.pdf", "https://www.bnm.gov.my/documents/20124/938039/pd-rmit-sep26.pdf",
            "technology risk, cybersecurity, cloud services, data centres, system availability and downtime, "
            "patching, cryptography, access control, digital services, cyber incident response, CISO",
        ),
        PolicyDoc(
            "ekyc", "Electronic Know-Your-Customer (e-KYC)", "e-KYC", "15 April 2024", "BNM/RH/PD 030-16",
            "ekyc.pdf", "https://www.bnm.gov.my/media/p2klcd44/pd_ekyc-apr2024.pdf",
            "online or digital customer onboarding, identity verification, biometrics, liveness detection, "
            "false acceptance rate (FAR), legal persons onboarding",
        ),
        PolicyDoc(
            "outsourcing", "Outsourcing", "Outsourcing", "23 October 2019", "BNM/RH/PD 028-93",
            "outsourcing.pdf", "https://www.bnm.gov.my/media/y35ai0je/pd_outsourcing_20191023.pdf",
            "outsourcing arrangements, third-party service providers, material outsourcing, sub-contracting, "
            "outsourcing agreements, offshore outsourcing, Bank approval of outsourcing",
        ),
        PolicyDoc(
            "complaints", "Complaints Handling", "Complaints Handling", "28 March 2025", "BNM/RH/PD 028-137",
            "complaints.pdf", "https://www.bnm.gov.my/media/cjgjkgjt/pd_complaints_handling.pdf",
            "customer complaints, complaint channels, acknowledgement and resolution turnaround times, "
            "complaints handling function, final decision, referral to an ombudsman",
        ),
        PolicyDoc(
            "ftfc", "Fair Treatment of Financial Consumers", "FTFC", "27 March 2024", "BNM/RH/PD 028-103",
            "ftfc.pdf", "https://www.bnm.gov.my/media/or4ffyyv/pd-ftfc-mar24.pdf",
            "fair treatment of consumers, fair contract terms, vulnerable consumers, product suitability and "
            "advice, staff remuneration and conduct, fair dealing",
        ),
    ]
}
