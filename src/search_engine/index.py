"""Field-aware inverted index."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .data import Corpus
from .tokenizer import Tokenizer

FIELDS = ("title", "abstract")
ALL = "all"  # title + abstract together, used by the single-field rankers


class InvertedIndex:
    """Maps each term to the documents and fields that contain it.

    postings       term   -> field -> [[doc_id, term_frequency], ...]
    doc_lengths    doc_id -> field -> number of terms
    avg_lengths    field  -> mean length over the corpus
    """

    def __init__(self, postings: dict, doc_lengths: dict, tokenizer_mode: str) -> None:
        self.postings = postings
        self.doc_lengths = doc_lengths
        self.tokenizer_mode = tokenizer_mode
        self.num_docs = len(doc_lengths)

        totals: Counter = Counter()
        for lengths in doc_lengths.values():
            totals.update(lengths)
        self.avg_lengths = {field: n / self.num_docs for field, n in totals.items()}

    @classmethod
    def build(cls, corpus: Corpus, tokenizer: Tokenizer) -> "InvertedIndex":
        postings: dict = {}
        doc_lengths: dict = {}
        for doc_id, doc in corpus.items():
            terms = {field: tokenizer.tokenize(doc[field]) for field in FIELDS}
            terms[ALL] = terms["title"] + terms["abstract"]
            doc_lengths[doc_id] = {field: len(t) for field, t in terms.items()}
            for field, field_terms in terms.items():
                for term, tf in Counter(field_terms).items():
                    postings.setdefault(term, {}).setdefault(field, []).append([doc_id, tf])
        return cls(postings, doc_lengths, tokenizer.mode)

    def document_frequency(self, term: str) -> int:
        """Number of documents containing ``term`` in any field."""
        if term not in self.postings:
            return 0
        return len(self.postings[term][ALL])

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tokenizer_mode": self.tokenizer_mode,
                    "doc_lengths": self.doc_lengths,
                    "postings": self.postings,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "InvertedIndex":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return cls(raw["postings"], raw["doc_lengths"], raw["tokenizer_mode"])
