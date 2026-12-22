"""Load SciFact in BEIR format: documents, queries and relevance judgments."""

from __future__ import annotations

import csv
import json
from pathlib import Path

Corpus = dict[str, dict[str, str]]   # doc_id   -> {"title": ..., "abstract": ...}
Queries = dict[str, str]             # query_id -> text
Qrels = dict[str, dict[str, int]]    # query_id -> {doc_id: relevance}


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_corpus(data_dir: Path) -> Corpus:
    return {
        row["_id"]: {"title": row["title"], "abstract": row["text"]}
        for row in _read_jsonl(Path(data_dir) / "corpus.jsonl")
    }


def load_split(data_dir: Path, split: str) -> tuple[Queries, Qrels]:
    """Return the judged queries of one split ("train" or "test")."""
    qrels: Qrels = {}
    with open(Path(data_dir) / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            relevance = int(row["score"])
            if relevance > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = relevance

    # queries.jsonl holds every split, so keep only the queries judged in this one.
    queries = {
        row["_id"]: row["text"]
        for row in _read_jsonl(Path(data_dir) / "queries.jsonl")
        if row["_id"] in qrels
    }
    return queries, qrels
