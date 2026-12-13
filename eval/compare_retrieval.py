"""Compare document ranking on the successful recorded search calls of the visible run."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable

import snowballstemmer

from kt3.tools import ROOT, TOKEN, Corpus


CUTOFFS = (1, 3, 5)


def terms(text: str) -> list[str]:
    return [word for word in TOKEN.findall(text.casefold().replace("ё", "е")) if len(word) >= 2]


def create_index(index: sqlite3.Connection, corpus: Corpus, normalize: Callable[[str], list[str]]) -> None:
    index.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id UNINDEXED, title, sections, body)")
    rows = []
    for doc in corpus.documents:
        metadata = doc["metadata"]
        _, _, body = (ROOT / doc["path"]).read_text(encoding="utf-8").split("---", 2)
        rows.append((metadata["doc_id"], " ".join(normalize(metadata["title"])),
                     " ".join(normalize(" ".join(doc["sections"]))), " ".join(normalize(body))))
    index.executemany("INSERT INTO docs VALUES (?, ?, ?, ?)", rows)


def fts_search(index: sqlite3.Connection, corpus: Corpus, normalize: Callable[[str], list[str]],
               query: str, recent: bool = False, **filters) -> list[str]:
    tokens = dict.fromkeys(normalize(query))
    match = " OR ".join(f'"{token}"' for token in tokens)
    # FTS5 returns lower BM25 ranks for better matches. Unmatched documents retain their date/ID tiebreakers.
    scores = dict(index.execute(
        "SELECT doc_id, -bm25(docs, 0, 5, 3, 1) FROM docs WHERE docs MATCH ?", (match,),
    )) if match else {}
    ranked = []
    for doc, effective in corpus.matching_documents(**filters):
        key = doc["metadata"]["doc_id"]
        ranked.append((effective if recent else "", scores.get(key, 0), effective, key))
    return [key for *_, key in sorted(ranked, reverse=True)[:5]]


def search_calls(entries: list[dict], visible: dict[str, dict]):
    for entry in entries:
        actual = (step for step in entry["output"]["steps"]
                  if step["step"] == "retrieve_documents" and "result" in step)
        expected = (step for step in visible[entry["id"]]["expected_steps"]
                    if step["step"] == "retrieve_documents")
        for event, target in zip(actual, expected):
            yield entry["id"], event, set(target["expected_result"]["doc_ids"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Saved run containing system traces on visible.jsonl.")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    entries = (report.get("router_comparison") or report["modes"])["system"]["traces"]
    visible = {record["id"]: record for record in map(
        json.loads, (ROOT / "eval" / "visible.jsonl").read_text(encoding="utf-8").splitlines(),
    )}
    calls = list(search_calls(entries, visible))
    if not calls:
        parser.error("The report has no successful search calls with visible document expectations.")

    stemmer = snowballstemmer.stemmer("russian")

    def stems(text: str) -> list[str]:
        return [word if word.isascii() else stemmer.stemWord(word) for word in terms(text)]

    corpus = Corpus()
    details = []
    with closing(corpus.db), closing(sqlite3.connect(":memory:")) as plain, closing(sqlite3.connect(":memory:")) as stemmed:
        create_index(plain, corpus, terms)
        create_index(stemmed, corpus, stems)
        for case_id, step, required in calls:
            rankings = {
                "prefix": step["result"]["ranked_doc_ids"],
                "fts5_bm25": fts_search(plain, corpus, terms, **step["input"]),
                "fts5_bm25_snowball": fts_search(stemmed, corpus, stems, **step["input"]),
            }
            details.append({"case_id": case_id, "step_index": step["step_index"],
                            "expected": sorted(required), "rankings": rankings})

    expected_count = sum(len(item["expected"]) for item in details)
    metrics = {name: {f"hits_at_{k}": sum(
        len(set(item["rankings"][name][:k]).intersection(item["expected"])) for item in details
    ) for k in CUTOFFS} for name in details[0]["rankings"]}
    print(json.dumps({"search_calls": len(details), "expected_documents": expected_count,
                      "metrics": metrics, "details": details}, indent=2))


if __name__ == "__main__":
    main()
