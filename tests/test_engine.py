import pytest

from search_engine.engine import SearchEngine, build_engine
from search_engine.expansion import QueryExpander
from search_engine.phrase import contains_phrase
from search_engine.ranking import FieldWeightedBM25
from search_engine.snippets import best_sentence, highlight_spans
from search_engine.tokenizer import Tokenizer


@pytest.fixture
def ranker(index):
    return FieldWeightedBM25(
        index, 1.5, {"title": 0.3, "abstract": 0.75}, {"title": 3.0, "abstract": 1.0}
    )


def test_search_returns_best_document_first(corpus, tokenizer, ranker):
    results = SearchEngine(corpus, tokenizer, ranker).search("aspirin and heart attacks")
    assert results[0].doc_id == "d1"
    assert results[0].rank == 1
    assert "aspirin" in results[0].snippet.lower()


def test_no_match_returns_nothing(corpus, tokenizer, ranker):
    assert SearchEngine(corpus, tokenizer, ranker).search("xyzzy") == []


def test_expansion_adds_new_terms_at_lower_weight(tokenizer):
    fake = {"heart": ["cardiac", "heart"]}
    expander = QueryExpander(tokenizer, 2, 0.5, lookup=lambda word, limit: fake.get(word, []))
    assert expander.expand("the heart") == [
        ("heart", 1.0),
        (tokenizer.tokenize("cardiac")[0], 0.5),
    ]


def test_wordnet_supplies_synonyms(tokenizer):
    assert QueryExpander(tokenizer, 2, 0.5).synonyms("car")


def test_contains_phrase_needs_an_unbroken_run_in_order():
    assert contains_phrase(["a", "b", "c"], ["b", "c"])
    assert not contains_phrase(["a", "b", "c"], ["a", "c"])
    assert not contains_phrase(["a", "b", "c"], ["c", "b"])
    assert not contains_phrase(["a"], [])


def test_phrase_boost_multiplies_matching_documents(corpus, tokenizer, ranker):
    query = "sleep deprived"  # both words are in d2, but not in this order
    plain = dict(SearchEngine(corpus, tokenizer, ranker).rank(query, 3))
    boosted = dict(SearchEngine(corpus, tokenizer, ranker, phrase_boost=2.0).rank(query, 3))
    assert boosted == plain

    query = "heart attack"
    plain = dict(SearchEngine(corpus, tokenizer, ranker).rank(query, 3))
    boosted = dict(SearchEngine(corpus, tokenizer, ranker, phrase_boost=2.0).rank(query, 3))
    assert boosted["d1"] == pytest.approx(2 * plain["d1"])


def test_snippet_picks_the_matching_sentence(tokenizer):
    text = "Nothing here. Yeast grew in glucose. The end."
    terms = tokenizer.tokenize("glucose yeast")
    assert best_sentence(text, terms, tokenizer, 200) == "Yeast grew in glucose."
    assert best_sentence("glucose " * 50, terms, tokenizer, 40).endswith("...")


def test_highlighting_matches_word_forms(tokenizer):
    text = "Two infections"
    spans = highlight_spans(text, tokenizer.tokenize("infection"), tokenizer)
    assert [text[a:b] for a, b in spans] == ["infections"]


def test_index_and_tokenizer_must_match(corpus, index):
    with pytest.raises(ValueError, match="build_index"):
        build_engine({"ranker": "tfidf"}, {}, corpus, index, Tokenizer("lemma"))
