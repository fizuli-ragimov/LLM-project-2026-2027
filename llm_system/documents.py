from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .schemas import DocumentSearch

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "corpus" / "documents"


def read_document(path: Path, root: Path) -> dict:
    opening, header, body = path.read_text(encoding="utf-8").split("---", 2)
    if opening.strip():
        raise ValueError(f"Invalid metadata: {path.name}")
    metadata = {k.strip(): v.strip().strip('"') for k, v in
                (line.split(":", 1) for line in header.splitlines() if line.strip())}
    sections = [{"heading": heading, "text": text.strip()} for heading, text in
                re.findall(r"^## ([^\n]+)\n+(.+?)(?=^## |\Z)", body, re.MULTILINE | re.DOTALL)]
    if not sections:
        raise ValueError(f"No sections: {path.name}")
    return {"metadata": metadata, "path": (Path("corpus/documents") / path.relative_to(root)).as_posix(),
            "sections": sections}


def effective_date(document: dict) -> str:
    metadata = document["metadata"]
    return metadata.get("published_at") or metadata["valid_from"]


def normalize(text: str) -> str:
    return text.casefold().replace("ё", "е")


class DocumentStore:
    def __init__(self, root: Path = DOCUMENTS):
        self.documents = {}
        for path in sorted(root.rglob("*.md")):
            doc = read_document(path, root)
            key = doc["metadata"]["doc_id"]
            if key in self.documents:
                raise ValueError(f"Duplicate document ID: {key}")
            self.documents[key] = doc
        if not self.documents:
            raise ValueError("Document corpus is empty.")
        self._catalog = [doc["metadata"] | {"sections": [s["heading"] for s in doc["sections"]]}
                         for doc in self.documents.values()]

    def catalog(self, as_of: str) -> list[dict]:
        return [entry for entry in self._catalog if (entry.get("published_at") or entry["valid_from"]) <= as_of]

    def search(self, request: DocumentSearch, as_of: str) -> list[dict]:
        candidates = {}
        for key, doc in self.documents.items():
            meta = doc["metadata"]
            effective = effective_date(doc)
            if effective > as_of or (request.doc_ids and key not in request.doc_ids):
                continue
            if request.kind and meta["document_type"] != request.kind:
                continue
            if request.plan and meta["plan"] not in (request.plan, "all"):
                continue
            if request.effective_on:
                when = request.effective_on
                if when > as_of or effective > when or (meta.get("valid_to") and meta["valid_to"] < when):
                    continue
            if request.published_between and not request.published_between.start <= effective <= request.published_between.end:
                continue
            candidates[key] = doc
        if not candidates:
            return []
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", normalize(request.query))))[:40]
        scores = {}
        if words and not request.doc_ids:
            with closing(sqlite3.connect(":memory:")) as index:
                index.execute("CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED, title, headings, body)")
                index.executemany("INSERT INTO docs VALUES (?, ?, ?, ?)", [
                    (key, normalize(doc["metadata"]["title"]), normalize(" ".join(s["heading"] for s in doc["sections"])),
                     normalize(" ".join(s["text"] for s in doc["sections"])))
                    for key, doc in self.documents.items()
                ])
                expression = " OR ".join('"' + word + '"' for word in words)
                scores = dict(index.execute("SELECT id, -bm25(docs, 0, 5, 3, 1) FROM docs WHERE docs MATCH ?", (expression,)))
            candidates = {key: doc for key, doc in candidates.items() if key in scores}
        def rank(key):
            score, effective = scores.get(key, 0), effective_date(candidates[key])
            return (effective, score, key) if request.order == "newest" else (score, effective, key)
        return [candidates[key] for key in sorted(candidates, key=rank, reverse=True)[:request.limit]]
