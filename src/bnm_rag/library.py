"""Adding, replacing and deleting policies from the app.

Changes go to a separate copy of the index in data/library. The original five PDFs and
their index are never touched, so the evaluation results stay valid and can be restored.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import pymupdf

from . import config
from .chunking import Chunk, chunk_document
from .config import DOCS, INDEX_DIR, PolicyDoc
from .retrieval import embed_chunks, open_collection

ORIGINALS = dict(DOCS)
FEW_PARAGRAPHS = 5  # fewer than this and the PDF is probably not in BNM's numbered layout
MAX_TOPICS = 15
MAX_PAGES = 300
LOCK = threading.RLock()  # one change at a time, since every visitor shares the same documents
ISSUED = re.compile(r"Issued on\s*:?\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})", re.I)
REFERENCE = re.compile(r"BNM/RH/([A-Z]+)\s*\d+[\s-]*\d+")
NOT_TITLES = re.compile(r"^(policy document|exposure draft|guidelines?|discussion paper)$", re.I)
COMMON_HEADINGS = re.compile(
    r"introduction|applicability|legal provision|effective date|interpretation|related|policy documents? and|superseded|footnotes|overview|enforcement", re.I
)


class NotAdded(Exception):
    """Why a file was left out, in words for the user."""


@dataclass
class Details:
    title: str
    short: str
    issued: str
    reference: str
    draft: bool


def _docs_file() -> Path:
    return config.LIBRARY_DIR / "docs.json"


def changed() -> bool:
    return _docs_file().exists()


def index_dir() -> Path:
    return config.LIBRARY_DIR if changed() else INDEX_DIR


def _show(docs: dict[str, PolicyDoc]) -> None:
    """DOCS is shared by every module, so it is updated in place."""
    if list(DOCS.items()) == list(docs.items()):
        return
    DOCS.clear()
    DOCS.update(docs)


def load() -> None:
    if changed():
        _show({d["id"]: PolicyDoc(**d) for d in json.loads(_docs_file().read_text(encoding="utf-8"))})
    else:
        _show(ORIGINALS)


# Reading the details from the PDF


def read_details(pdf: pymupdf.Document, filename: str) -> Details:
    """BNM covers show the title in the largest type, with the issue date and reference in small print."""
    lines = []
    for block in pdf[0].get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if text:
                lines.append((line["bbox"][1], max(s["size"] for s in line["spans"]), text))
    cover = "\n".join(text for *_, text in lines)
    front = cover + "\n" + "\n".join(pdf[i].get_text() for i in range(1, min(3, len(pdf))))
    issued, reference = ISSUED.search(front), REFERENCE.search(cover) or REFERENCE.search(front)
    draft = bool(re.search(r"^\s*exposure draft\s*$", cover, re.I | re.M)) or bool(reference and reference[1] == "ED")

    titles = [line for line in lines if not NOT_TITLES.match(line[2]) and re.search(r"[A-Za-z]{3}", line[2])]
    largest = max((size for _, size, _ in titles), default=0)
    title = " ".join(text for _, size, text in sorted(titles) if size > largest - 0.5) if largest >= 14 else ""
    if not title or len(title) > 150:
        title = (pdf.metadata.get("title") or "").strip() or re.sub(r"[_\-\s]+", " ", Path(filename).stem).strip()
    name = re.search(r"\(([A-Za-z][\w-]{1,11})\)\s*$", title)
    short = name[1] if name else title
    if draft:
        title, short = f"{title} (exposure draft)", f"{short} draft"
    return Details(title, short, " ".join(issued[1].split()) if issued else "", " ".join(reference[0].split()) if reference else "", draft)


def topics(chunks: list[Chunk]) -> str:
    """The document's own headings, which tell the agent what it covers."""
    found: dict[str, None] = {}
    for chunk in chunks:
        for part in chunk.section.split(" > "):
            heading = re.sub(r"^\d+\s+", "", part).strip()
            if heading and not COMMON_HEADINGS.search(heading) and not re.match(r"(appendix|annex|page) ", heading, re.I):
                found.setdefault(heading.lower())
    return ", ".join(list(found)[:MAX_TOPICS])


def _date(text: str) -> datetime | None:
    for style in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text, style)
        except ValueError:
            pass
    return None


def _plain(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", re.sub(r"\((?!exposure)[^)]*\)", "", title.lower())))


def older_version(details: Details) -> PolicyDoc | None:
    """The same policy already in the list. A draft never counts as a version of the policy in force."""
    for doc in DOCS.values():
        same_reference = details.reference and details.reference == doc.reference
        if details.draft == ("(exposure draft)" in doc.title) and (same_reference or _plain(details.title) == _plain(doc.title)):
            return doc
    return None


# Changing the index


def _new_id(short: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "", short.lower())[:30] or "document"
    id_, n = base, 2
    while id_ in DOCS:
        id_, n = f"{base}{n}", n + 1
    return id_


def _start_copy() -> None:
    """The first change copies the original index, vectors included, so nothing is embedded twice."""
    if changed():
        return
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    source, copy = open_collection(INDEX_DIR).get(include=["embeddings", "metadatas"]), open_collection(config.LIBRARY_DIR)
    copy.upsert(ids=source["ids"], embeddings=source["embeddings"], metadatas=source["metadatas"])
    (config.LIBRARY_DIR / "chunks.json").write_bytes((INDEX_DIR / "chunks.json").read_bytes())


def _write(path: Path, content) -> None:
    """Written beside the file, then swapped in, so nobody reads half a file."""
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    draft.replace(path)


def _save(docs: dict[str, PolicyDoc], doc_id: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Swap one document's pieces for new ones. No pieces means the document is deleted."""
    _start_copy()
    collection, chunks_file = open_collection(config.LIBRARY_DIR), config.LIBRARY_DIR / "chunks.json"
    collection.delete(where={"doc_id": doc_id})
    if chunks:
        collection.add(ids=[c.id for c in chunks], embeddings=vectors, metadatas=[{"doc_id": c.doc_id} for c in chunks])
    kept = [c for c in json.loads(chunks_file.read_text(encoding="utf-8")) if c["doc_id"] != doc_id]
    _write(chunks_file, kept + [c.to_dict() for c in chunks])
    _write(_docs_file(), [asdict(d) for d in docs.values()])
    _show(docs)


def add(filename: str, data: bytes, progress: Callable[[str], None] = print) -> str:
    """Index one PDF. Returns a message for the user, or raises NotAdded with the reason."""
    with LOCK:
        return _add(filename, data, progress)


def _add(filename: str, data: bytes, progress: Callable[[str], None]) -> str:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise NotAdded("it is locked with a password.")
            if len(pdf) > MAX_PAGES:
                raise NotAdded(f"it has {len(pdf)} pages and the limit is {MAX_PAGES}.")
            if not any(page.get_text().strip() for page in pdf):
                raise NotAdded("it has no readable text. It is probably a scan.")
            details = read_details(pdf, filename)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, IndexError) as error:
        raise NotAdded("it is not a readable PDF.") from error

    old = older_version(details)
    if old and (new_date := _date(details.issued)) and (old_date := _date(old.issued)):
        if new_date == old_date:
            raise NotAdded(f"{old.title}, issued {old.issued}, is already in the list.")
        if new_date < old_date:
            raise NotAdded(f"it was issued {details.issued}, but the list has a newer version from {old.issued}. Delete that one first to use this.")

    doc_id = old.id if old else _new_id(details.short)
    doc = PolicyDoc(
        doc_id, details.title, old.short if old else details.short, details.issued, details.reference,
        f"{doc_id}-{hashlib.sha256(data).hexdigest()[:8]}.pdf", "", "", uploaded=True,
    )
    existed = doc.path.exists()
    doc.path.parent.mkdir(parents=True, exist_ok=True)
    doc.path.write_bytes(data)
    try:
        chunks = chunk_document(doc)
        if not chunks:
            raise NotAdded("no text was found after the cover page.")
        about = ORIGINALS[doc_id].about if old and doc_id in ORIGINALS else topics(chunks)
        doc = replace(doc, about=about or doc.title)
        vectors = embed_chunks(chunks, progress)
        _save({**DOCS, doc_id: doc}, doc_id, chunks, vectors)
    except BaseException:  # also when the user leaves the page halfway
        if not existed:
            doc.path.unlink(missing_ok=True)
        raise
    if old and old.uploaded and old.path != doc.path:
        old.path.unlink(missing_ok=True)

    numbered = len({c.para for c in chunks if c.para})
    message = f"{'Replaced' if old else 'Added'} {doc.title}"
    if old:
        message += f": {old.issued or 'undated'} version is now {doc.issued or 'undated'}"
    elif doc.issued:
        message += f", issued {doc.issued}"
    message += f". {numbered} numbered paragraphs, {len(chunks)} pieces."
    if numbered < FEW_PARAGRAPHS:
        message += " It does not use BNM's paragraph numbers, so answers will cite pages only."
    return message


def remove(doc_id: str) -> None:
    with LOCK:
        doc = DOCS.get(doc_id)
        if doc is None or len(DOCS) == 1:  # already gone, or the last one left
            return
        _save({k: d for k, d in DOCS.items() if k != doc_id}, doc_id, [], [])
        if doc.uploaded:
            doc.path.unlink(missing_ok=True)


def reset() -> None:
    """Back to the original five. The database is emptied, not deleted, because Windows locks open files."""
    with LOCK:
        if not changed():
            return
        collection = open_collection(config.LIBRARY_DIR)
        _docs_file().unlink()
        if ids := collection.get(include=[])["ids"]:
            collection.delete(ids=ids)
        for pdf in (config.LIBRARY_DIR / "pdfs").glob("*.pdf"):
            pdf.unlink()
        _show(ORIGINALS)
