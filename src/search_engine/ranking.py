"""The rankers being compared.

Every ranker has the same interface: ``score(query)`` takes a list of
``(term, weight)`` pairs and returns ``{doc_id: score}``. Original query terms
have weight 1.0; expansion synonyms have a lower weight.
"""

from __future__ import annotations

import math
from collections import Counter

from .index import ALL, InvertedIndex

WeightedTerms = list[tuple[str, float]]
Scores = dict[str, float]


def rank(scores: Scores, k: int) -> list[tuple[str, float]]:
    """Top ``k`` by score. Ties break on doc_id, so runs are repeatable."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


class TFIDFRanker:
    """Cosine similarity between tf-idf vectors: (1 + log tf) * log(N / df)."""

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        # A document's length must cover ALL its terms, not only those in the
        # query. Otherwise every match for a one-word query scores exactly 1.
        squared: dict[str, float] = dict.fromkeys(index.doc_lengths, 0.0)
        for term, fields in index.postings.items():
            idf = self._idf(term)
            for doc_id, tf in fields[ALL]:
                squared[doc_id] += ((1 + math.log(tf)) * idf) ** 2
        self.doc_norms = {doc_id: math.sqrt(s) for doc_id, s in squared.items()}

    def _idf(self, term: str) -> float:
        return math.log(self.index.num_docs / self.index.document_frequency(term))

    def score(self, query: WeightedTerms) -> Scores:
        counts: Counter = Counter()
        for term, weight in query:
            if term in self.index.postings:
                counts[term] += weight

        scores: Scores = {}
        query_squared = 0.0
        for term, count in counts.items():
            idf = self._idf(term)
            # log(count) is negative for down-weighted synonyms (count < 1),
            # so those contribute their weight directly.
            query_weight = (1 + math.log(count) if count >= 1 else count) * idf
            query_squared += query_weight**2
            for doc_id, tf in self.index.postings[term][ALL]:
                doc_weight = (1 + math.log(tf)) * idf
                scores[doc_id] = scores.get(doc_id, 0.0) + query_weight * doc_weight

        query_norm = math.sqrt(query_squared)
        return {
            doc_id: s / (query_norm * self.doc_norms[doc_id])
            for doc_id, s in scores.items()
            if s > 0
        }


class _BM25Base:
    """Settings and idf shared by the two field-weighted rankers.

    k1             how quickly repeated terms stop adding to the score
    b              per field: 0 ignores document length, 1 fully corrects for it
    field_weights  how much a match in each field counts
    """

    def __init__(
        self,
        index: InvertedIndex,
        k1: float,
        b: dict[str, float],
        field_weights: dict[str, float],
    ) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.field_weights = field_weights
        # Length correction: 1.0 for a field of average length, more if longer,
        # less if shorter. Computed once here because scoring uses it constantly.
        self.length_norm = {
            field: {
                doc_id: 1 - b[field] + b[field] * lengths[field] / index.avg_lengths[field]
                for doc_id, lengths in index.doc_lengths.items()
            }
            for field in field_weights
        }

    def _idf(self, term: str) -> float:
        n, df = self.index.num_docs, self.index.document_frequency(term)
        return math.log((n - df + 0.5) / (df + 0.5) + 1)


class FieldWeightedBM25(_BM25Base):
    """Score each field with BM25, then add up the weighted field scores.

    Given the single field "all", this is ordinary BM25.
    """

    def score(self, query: WeightedTerms) -> Scores:
        scores: Scores = {}
        for term, term_weight in query:
            if term not in self.index.postings:
                continue
            idf = self._idf(term)
            for field, field_weight in self.field_weights.items():
                norm = self.length_norm[field]
                for doc_id, tf in self.index.postings[term].get(field, []):
                    saturated = tf * (self.k1 + 1) / (tf + self.k1 * norm[doc_id])
                    scores[doc_id] = (
                        scores.get(doc_id, 0.0) + term_weight * field_weight * idf * saturated
                    )
        return scores


class BM25F(_BM25Base):
    """Standard BM25F: combine the fields first, then saturate once.

    A term's weighted, length-normalised frequencies are added across fields
    to give one pseudo-frequency. Matching in both title and abstract therefore
    has diminishing returns, unlike FieldWeightedBM25, where each field
    saturates separately and the scores add up.
    """

    def score(self, query: WeightedTerms) -> Scores:
        scores: Scores = {}
        for term, term_weight in query:
            if term not in self.index.postings:
                continue
            idf = self._idf(term)
            pseudo_tf: dict[str, float] = {}
            for field, field_weight in self.field_weights.items():
                norm = self.length_norm[field]
                for doc_id, tf in self.index.postings[term].get(field, []):
                    pseudo_tf[doc_id] = pseudo_tf.get(doc_id, 0.0) + (
                        field_weight * tf / norm[doc_id]
                    )
            for doc_id, tf in pseudo_tf.items():
                scores[doc_id] = scores.get(doc_id, 0.0) + (
                    term_weight * idf * tf * (self.k1 + 1) / (tf + self.k1)
                )
        return scores
