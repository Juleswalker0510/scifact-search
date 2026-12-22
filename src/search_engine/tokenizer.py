"""Turn raw text into index terms."""

from __future__ import annotations

import re

import nltk
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

NLTK_PACKAGES = [
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger_eng",
]


def download_nltk_data() -> None:
    for package in NLTK_PACKAGES:
        if not nltk.download(package, quiet=True):
            raise RuntimeError(f"Could not download NLTK package '{package}'")


class Tokenizer:
    """Lower-case, strip punctuation, split, drop stopwords, then normalise.

    mode="stem"  : Porter stemming. Fast; can produce non-words ("studi").
    mode="lemma" : POS-tag, then WordNet lemmatisation. Slower; real words.
    """

    PUNCTUATION = re.compile(r"[^\w\s]")
    # First letter of a Penn Treebank tag -> WordNet part of speech.
    WORDNET_POS = {"J": "a", "V": "v", "N": "n", "R": "r"}

    def __init__(self, mode: str = "stem") -> None:
        if mode not in ("stem", "lemma"):
            raise ValueError("mode must be 'stem' or 'lemma'")
        self.mode = mode
        self.stopwords = set(stopwords.words("english"))
        self._stemmer = PorterStemmer()
        self._lemmatizer = WordNetLemmatizer()

    def words(self, text: str) -> list[str]:
        """Lower-cased words, before stopword removal and normalisation."""
        return word_tokenize(self.PUNCTUATION.sub("", text.lower()))

    def tokenize(self, text: str) -> list[str]:
        """Return the index terms of ``text``, in order, repeats included.

        Order matters: phrase matching compares runs of terms.
        """
        words = self.words(text)
        if self.mode == "stem":
            return [self._stemmer.stem(w) for w in words if w not in self.stopwords]
        # The POS tagger needs the full sentence, so stopwords are removed after.
        lemmas = [
            self._lemmatizer.lemmatize(word, self.WORDNET_POS.get(tag[0], "n"))
            for word, tag in pos_tag(words)
        ]
        return [lemma for lemma in lemmas if lemma not in self.stopwords]
