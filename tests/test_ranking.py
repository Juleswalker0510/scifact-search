"""Rankers checked against scores worked out by hand on a tiny index."""

import math

import pytest

from search_engine.index import InvertedIndex
from search_engine.ranking import BM25F, FieldWeightedBM25, TFIDFRanker, rank

K1 = 1.5
B = {"title": 0.3, "abstract": 0.75, "all": 0.75}
WEIGHTS = {"title": 3.0, "abstract": 1.0}


@pytest.fixture
def tiny():
    """"gene" is in documents a and b, "cell" is only in b."""
    postings = {
        "gene": {"title": [["a", 1]], "abstract": [["a", 2], ["b", 1]], "all": [["a", 3], ["b", 1]]},
        "cell": {"abstract": [["b", 1]], "all": [["b", 1]]},
    }
    lengths = {
        "a": {"title": 2, "abstract": 10, "all": 12},
        "b": {"title": 4, "abstract": 20, "all": 24},
        "c": {"title": 3, "abstract": 15, "all": 18},
    }
    return InvertedIndex(postings, lengths, "stem")


IDF_GENE = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)
TITLE_NORM = 1 - 0.3 + 0.3 * 2 / 3
ABSTRACT_NORM = 1 - 0.75 + 0.75 * 10 / 15


def saturate(tf, norm=1.0):
    return tf * (K1 + 1) / (tf + K1 * norm)


def test_field_weighted_bm25_adds_separate_field_scores(tiny):
    scores = FieldWeightedBM25(tiny, K1, B, WEIGHTS).score([("gene", 1.0)])
    expected = IDF_GENE * (3.0 * saturate(1, TITLE_NORM) + 1.0 * saturate(2, ABSTRACT_NORM))
    assert scores["a"] == pytest.approx(expected)


def test_bm25f_combines_fields_before_saturating(tiny):
    scores = BM25F(tiny, K1, B, WEIGHTS).score([("gene", 1.0)])
    pseudo_tf = 3.0 * 1 / TITLE_NORM + 1.0 * 2 / ABSTRACT_NORM
    assert scores["a"] == pytest.approx(IDF_GENE * saturate(pseudo_tf))


def test_both_reduce_to_bm25_with_one_field(tiny):
    query = [("gene", 1.0), ("cell", 1.0)]
    a = FieldWeightedBM25(tiny, K1, B, {"all": 1.0}).score(query)
    b = BM25F(tiny, K1, B, {"all": 1.0}).score(query)
    assert a == pytest.approx(b)


def test_tfidf_is_cosine_over_the_whole_document(tiny):
    scores = TFIDFRanker(tiny).score([("gene", 1.0)])
    # a contains only "gene". b also contains "cell", so it is a weaker match.
    # (If the norm covered query terms only, both would wrongly score 1.)
    gene, cell = math.log(3 / 2), math.log(3 / 1)
    assert scores["a"] == pytest.approx(1.0)
    assert scores["b"] == pytest.approx(gene / math.hypot(gene, cell))


def test_term_weight_scales_bm25(tiny):
    ranker = FieldWeightedBM25(tiny, K1, B, WEIGHTS)
    full, half = ranker.score([("gene", 1.0)]), ranker.score([("gene", 0.5)])
    assert half["a"] == pytest.approx(full["a"] / 2)


@pytest.mark.parametrize("ranker", [TFIDFRanker, lambda i: BM25F(i, K1, B, WEIGHTS)])
def test_unknown_terms_match_nothing(tiny, ranker):
    assert ranker(tiny).score([("notaword", 1.0)]) == {}


def test_rank_sorts_and_breaks_ties_by_id():
    assert rank({"b": 1.0, "a": 1.0, "c": 2.0}, k=2) == [("c", 2.0), ("a", 1.0)]
