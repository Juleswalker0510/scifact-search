import pytest

from search_engine.tokenizer import Tokenizer


def test_lowercases_and_removes_punctuation_and_stopwords(tokenizer):
    assert tokenizer.tokenize("The Heart, of Mice!") == ["heart", "mice"]


def test_stemming_merges_word_forms_and_keeps_repeats(tokenizer):
    terms = tokenizer.tokenize("infected infection")
    assert len(terms) == 2
    assert len(set(terms)) == 1


def test_empty_text(tokenizer):
    assert tokenizer.tokenize("") == []


def test_lemma_mode_uses_part_of_speech():
    assert "be" not in Tokenizer("lemma").tokenize("The cells were dividing")
    assert "cell" in Tokenizer("lemma").tokenize("The cells were dividing")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        Tokenizer("other")
