"""Query expansion with WordNet synonyms."""

from __future__ import annotations

from nltk.corpus import wordnet

from .ranking import WeightedTerms
from .tokenizer import Tokenizer


def wordnet_synonyms(word: str, limit: int) -> list[str]:
    """Up to ``limit`` single-word noun synonyms, most common sense first."""
    synonyms: list[str] = []
    for synset in wordnet.synsets(word, pos=wordnet.NOUN):
        for lemma in synset.lemmas():
            name = lemma.name().lower()
            if "_" not in name and name != word and name not in synonyms:
                synonyms.append(name)
                if len(synonyms) == limit:
                    return synonyms
    return synonyms


class QueryExpander:
    """Adds synonyms to a query at a reduced weight."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        max_synonyms: int,
        synonym_weight: float,
        lookup=wordnet_synonyms,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_synonyms = max_synonyms
        self.synonym_weight = synonym_weight
        self.lookup = lookup

    def synonyms(self, query: str) -> list[str]:
        """New index terms to add to ``query``.

        Synonyms are looked up for the original words, because WordNet doesn't
        contain stems, and are then normalised so that they match the index.
        """
        seen = set(self.tokenizer.tokenize(query))
        added: list[str] = []
        for word in self.tokenizer.words(query):
            if word in self.tokenizer.stopwords:
                continue
            for synonym in self.lookup(word, self.max_synonyms):
                for term in self.tokenizer.tokenize(synonym):
                    if term not in seen:
                        seen.add(term)
                        added.append(term)
        return added

    def expand(self, query: str) -> WeightedTerms:
        original = [(term, 1.0) for term in self.tokenizer.tokenize(query)]
        return original + [(term, self.synonym_weight) for term in self.synonyms(query)]
