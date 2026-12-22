"""The full query pipeline: tokenise -> expand -> score -> phrase boost."""

from __future__ import annotations

from dataclasses import dataclass

from .data import Corpus
from .expansion import QueryExpander
from .index import ALL, InvertedIndex
from .phrase import contains_phrase
from .ranking import BM25F, FieldWeightedBM25, TFIDFRanker, rank
from .snippets import best_sentence
from .tokenizer import Tokenizer


@dataclass
class SearchResult:
    rank: int
    doc_id: str
    score: float
    title: str
    snippet: str


class SearchEngine:
    def __init__(
        self,
        corpus: Corpus,
        tokenizer: Tokenizer,
        ranker,
        expander: QueryExpander | None = None,
        phrase_boost: float = 1.0,
        rerank_depth: int = 100,
        snippet_length: int = 200,
    ) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.ranker = ranker
        self.expander = expander
        self.phrase_boost = phrase_boost
        self.rerank_depth = rerank_depth
        self.snippet_length = snippet_length
        self._doc_terms: dict[str, list[list[str]]] = {}  # filled by phrase_matches

    def rank(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return the top ``k`` as (doc_id, score) pairs."""
        terms = self.tokenizer.tokenize(query)
        weighted = self.expander.expand(query) if self.expander else [(t, 1.0) for t in terms]
        scores = self.ranker.score(weighted)
        if self.phrase_boost == 1.0:
            return rank(scores, k)

        # Phrase matching reads the document text, so only the best candidates
        # are checked. The depth is larger than k, so a boosted document can
        # move into the top k rather than only within it.
        candidates = dict(rank(scores, max(k, self.rerank_depth)))
        for doc_id in candidates:
            if self.phrase_matches(doc_id, terms):
                candidates[doc_id] *= self.phrase_boost
        return rank(candidates, k)

    def phrase_matches(self, doc_id: str, terms: list[str]) -> bool:
        # Tokenising is slow, so each document's terms are kept after first use.
        if doc_id not in self._doc_terms:
            self._doc_terms[doc_id] = [
                self.tokenizer.tokenize(text) for text in self.corpus[doc_id].values()
            ]
        return any(contains_phrase(field, terms) for field in self._doc_terms[doc_id])

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        """Return the top ``k`` with titles and snippets, ready to display."""
        terms = self.tokenizer.tokenize(query)
        return [
            SearchResult(
                rank=position,
                doc_id=doc_id,
                score=score,
                title=self.corpus[doc_id]["title"],
                snippet=best_sentence(
                    self.corpus[doc_id]["abstract"], terms, self.tokenizer, self.snippet_length
                ),
            )
            for position, (doc_id, score) in enumerate(self.rank(query, k), start=1)
        ]


def build_engine(
    system: dict, config: dict, corpus: Corpus, index: InvertedIndex, tokenizer: Tokenizer
) -> SearchEngine:
    """Create the engine described by one entry of ``systems`` in the config."""
    if index.tokenizer_mode != tokenizer.mode:
        raise ValueError(
            f"The index was built with '{index.tokenizer_mode}' but the config says "
            f"'{tokenizer.mode}'. Run scripts/build_index.py again."
        )

    k1, b, weights = config["bm25"]["k1"], config["bm25"]["b"], config["bm25"]["field_weights"]
    rankers = {
        "tfidf": lambda: TFIDFRanker(index),
        "bm25": lambda: FieldWeightedBM25(index, k1, {ALL: b[ALL]}, {ALL: 1.0}),
        "field_weighted_bm25": lambda: FieldWeightedBM25(index, k1, b, weights["field_weighted_bm25"]),
        "bm25f": lambda: BM25F(index, k1, b, weights["bm25f"])
    }

    expander = None
    if system.get("expand"):
        expander = QueryExpander(tokenizer, **config["expansion"])
    return SearchEngine(
        corpus=corpus,
        tokenizer=tokenizer,
        ranker=rankers[system["ranker"]](),
        expander=expander,
        phrase_boost=config["phrase"]["boost"] if system.get("phrase") else 1.0,
        rerank_depth=config["phrase"]["rerank_depth"],
        snippet_length=config["search"]["snippet_length"],
    )
