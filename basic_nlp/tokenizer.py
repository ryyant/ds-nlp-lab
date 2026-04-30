"""Word and sentence tokenization using NLTK or spaCy."""

from __future__ import annotations

import nltk
from nltk.tokenize import sent_tokenize as _sent_tokenize
from nltk.tokenize import word_tokenize as _word_tokenize


def _ensure_nltk_data() -> None:
    """Download required NLTK tokenizer data if not already present."""
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


class Tokenizer:
    """Word and sentence tokenization powered by NLTK or spaCy.

    Parameters
    ----------
    backend : ``"nltk"`` | ``"spacy"``
        Which library to use for tokenization.
    language : str
        Language name passed to NLTK (ignored when *backend* is ``"spacy"``).
    """

    def __init__(self, backend: str = "nltk", language: str = "english") -> None:
        if backend not in ("nltk", "spacy"):
            raise ValueError(f"backend must be 'nltk' or 'spacy', got '{backend}'")
        self.backend = backend
        self.language = language
        self._nlp = None

        if backend == "nltk":
            _ensure_nltk_data()

    @property
    def _spacy_nlp(self):
        """Lazy-load the spaCy model on first access."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        return self._nlp

    def word_tokenize(self, text: str) -> list[str]:
        """Split *text* into a list of word tokens."""
        if self.backend == "spacy":
            return [token.text for token in self._spacy_nlp(text)]
        return _word_tokenize(text, language=self.language)

    def sent_tokenize(self, text: str) -> list[str]:
        """Split *text* into a list of sentences."""
        if self.backend == "spacy":
            return [sent.text.strip() for sent in self._spacy_nlp(text).sents]
        return _sent_tokenize(text, language=self.language)

    def word_tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        """Apply :meth:`word_tokenize` to every string in *texts*."""
        return [self.word_tokenize(t) for t in texts]

    def sent_tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        """Apply :meth:`sent_tokenize` to every string in *texts*."""
        return [self.sent_tokenize(t) for t in texts]

    def __repr__(self) -> str:
        return f"Tokenizer(backend={self.backend!r}, language={self.language!r})"
