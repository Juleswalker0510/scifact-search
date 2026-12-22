"""Run an engine over a set of judged queries."""

from __future__ import annotations

import pandas as pd

from .data import Qrels, Queries
from .engine import SearchEngine
from .metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k

METRICS = {
    "nDCG@10": lambda ranking, rel: ndcg_at_k(ranking, rel, 10),
    "MRR@10": lambda ranking, rel: reciprocal_rank_at_k(ranking, rel, 10),
    "Recall@10": lambda ranking, rel: recall_at_k(ranking, rel, 10),
    "Recall@100": lambda ranking, rel: recall_at_k(ranking, rel, 100),
    "P@10": lambda ranking, rel: precision_at_k(ranking, rel, 10),
}


def evaluate(engine: SearchEngine, queries: Queries, qrels: Qrels) -> pd.DataFrame:
    """One row per query, one column per metric. Use ``.mean()`` for the summary."""
    rows = {}
    for query_id, text in queries.items():
        ranking = [doc_id for doc_id, _ in engine.rank(text, k=100)]
        rows[query_id] = {name: f(ranking, qrels[query_id]) for name, f in METRICS.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("query_id")
