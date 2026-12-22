"""Ranking metrics. Each takes a ranked list of doc_ids and {doc_id: relevance}."""

from __future__ import annotations

import math


def precision_at_k(ranking: list[str], relevant: dict[str, int], k: int) -> float:
    """Share of the top k places filled by relevant documents."""
    return sum(doc in relevant for doc in ranking[:k]) / k


def recall_at_k(ranking: list[str], relevant: dict[str, int], k: int) -> float:
    """Share of the relevant documents found in the top k."""
    return sum(doc in relevant for doc in ranking[:k]) / len(relevant)


def reciprocal_rank_at_k(ranking: list[str], relevant: dict[str, int], k: int) -> float:
    """1 / position of the first relevant document, or 0 if none is in the top k."""
    for position, doc in enumerate(ranking[:k], start=1):
        if doc in relevant:
            return 1 / position
    return 0.0


def ndcg_at_k(ranking: list[str], relevant: dict[str, int], k: int) -> float:
    """Discounted gain of the ranking divided by that of a perfect ranking.

    A relevant document counts for less the lower it is placed.
    """

    def dcg(gains) -> float:
        return sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))

    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    return dcg(relevant.get(doc, 0) for doc in ranking[:k]) / ideal
