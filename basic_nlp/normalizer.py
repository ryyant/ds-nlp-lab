"""Stemming and lemmatization for token lists."""

from __future__ import annotations

from nltk.stem import PorterStemmer, SnowballStemmer


class TextNormalizer:
    """Stemming (NLTK) and lemmatization (spaCy) for token lists.

    Parameters
    ----------
    stemmer : ``"porter"`` | ``"snowball"``
        Which NLTK stemmer to use.
    language : str
        Language for the Snowball stemmer (ignored for Porter).
    """

    def __init__(
        self,
        stemmer: str = "snowball",
        language: str = "english",
    ) -> None:
        if stemmer == "porter":
            self._stemmer = PorterStemmer()
        elif stemmer == "snowball":
            self._stemmer = SnowballStemmer(language)
        else:
            raise ValueError(f"stemmer must be 'porter' or 'snowball', got '{stemmer}'")

        self._stemmer_name = stemmer
        self._nlp = None

    @property
    def _spacy_nlp(self):
        """Lazy-load a spaCy model with only the lemmatizer enabled."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        return self._nlp

    def stem(self, tokens: list[str]) -> list[str]:
        """Apply the configured stemmer to each token."""
        return [self._stemmer.stem(t) for t in tokens]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        """Lemmatize tokens using spaCy's vocabulary-based lemmatizer."""
        doc = self._spacy_nlp(" ".join(tokens))
        return [token.lemma_ for token in doc]

    def stem_batch(self, token_lists: list[list[str]]) -> list[list[str]]:
        """Apply :meth:`stem` to every token list."""
        return [self.stem(tokens) for tokens in token_lists]

    def lemmatize_batch(self, token_lists: list[list[str]]) -> list[list[str]]:
        """Apply :meth:`lemmatize` to every token list."""
        return [self.lemmatize(tokens) for tokens in token_lists]

    def __repr__(self) -> str:
        return f"TextNormalizer(stemmer={self._stemmer_name!r})"
