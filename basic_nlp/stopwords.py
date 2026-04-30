"""Stopword removal using the NLTK corpus."""

from __future__ import annotations

import nltk
from nltk.corpus import stopwords as _sw_corpus


def _ensure_stopwords() -> None:
    """Download the NLTK stopwords corpus if not already present."""
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


class StopwordRemover:
    """Removes stopwords from token lists using the NLTK corpus.

    Parameters
    ----------
    language : str
        Language name recognized by ``nltk.corpus.stopwords``.
    extra_stopwords : set[str] | None
        Additional words to treat as stopwords.
    keep_words : set[str] | None
        Words to exclude from the stopword set (even if they normally are).
    """

    def __init__(
        self,
        language: str = "english",
        extra_stopwords: set[str] | None = None,
        keep_words: set[str] | None = None,
    ) -> None:
        _ensure_stopwords()
        base = set(_sw_corpus.words(language))
        if extra_stopwords:
            base |= extra_stopwords
        if keep_words:
            base -= keep_words
        self._stopwords = frozenset(base)

    @property
    def stopwords(self) -> frozenset[str]:
        """The active set of stopwords."""
        return self._stopwords

    def remove(self, tokens: list[str]) -> list[str]:
        """Return *tokens* with stopwords filtered out."""
        return [t for t in tokens if t.lower() not in self._stopwords]

    def remove_batch(self, token_lists: list[list[str]]) -> list[list[str]]:
        """Apply :meth:`remove` to every token list."""
        return [self.remove(tokens) for tokens in token_lists]

    def __repr__(self) -> str:
        return f"StopwordRemover(n_stopwords={len(self._stopwords)})"
