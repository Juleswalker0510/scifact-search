import math

import pytest

from search_engine.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k

RANKING = ["x", "a", "y", "b"]
RELEVANT = {"a": 1, "b": 1, "missing": 1}


def test_precision_and_recall():
    assert precision_at_k(RANKING, RELEVANT, 2) == 1 / 2
    assert recall_at_k(RANKING, RELEVANT, 4) == 2 / 3


def test_precision_counts_missing_results_as_wrong():
    assert precision_at_k(["a"], RELEVANT, 10) == 1 / 10


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(RANKING, RELEVANT, 10) == 1 / 2
    assert reciprocal_rank_at_k(RANKING, RELEVANT, 1) == 0


def test_ndcg_matches_hand_calculation():
    found = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, RELEVANT, 10) == pytest.approx(found / ideal)


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(1)
