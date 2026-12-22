"""Phrase boosting: reward documents that contain the query as a phrase."""

from __future__ import annotations


def contains_phrase(terms: list[str], phrase: list[str]) -> bool:
    """True if ``phrase`` appears in ``terms`` as one unbroken run."""
    n = len(phrase)
    if n == 0:
        return False
    return any(terms[i : i + n] == phrase for i in range(len(terms) - n + 1))
