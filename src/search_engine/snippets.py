"""Choose and highlight the sentence that best explains a result."""

from __future__ import annotations

import re

from .tokenizer import Tokenizer

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"\w+")


def best_sentence(text: str, query_terms: list[str], tokenizer: Tokenizer, max_len: int) -> str:
    """The sentence containing the most distinct query terms, shortened to fit."""
    wanted = set(query_terms)
    sentences = SENTENCE_END.split(text)
    best = max(sentences, key=lambda s: len(wanted & set(tokenizer.tokenize(s))))
    if len(best) > max_len:
        best = best[:max_len].rsplit(" ", 1)[0] + "..."
    return best


def highlight_spans(text: str, query_terms: list[str], tokenizer: Tokenizer) -> list[tuple[int, int]]:
    """(start, end) of each word in ``text`` that matches a query term.

    Words are compared after stemming, so "mutations" matches "mutation".
    """
    wanted = set(query_terms)
    return [m.span() for m in WORD.finditer(text) if wanted & set(tokenizer.tokenize(m.group()))]
