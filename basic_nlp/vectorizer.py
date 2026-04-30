"""Text vectorization: Bag-of-Words, TF-IDF, and transformer embeddings."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TextVectorizer:
    """Bag-of-Words, TF-IDF, or dense transformer embeddings.

    For BoW / TF-IDF the standard scikit-learn ``fit`` / ``transform`` API is
    exposed.  For transformer embeddings, :meth:`embed` uses
    ``sentence-transformers`` and returns dense numpy arrays.

    Parameters
    ----------
    method : ``"bow"`` | ``"tfidf"`` | ``"transformer"``
        Vectorization strategy.
    transformer_model : str
        ``sentence-transformers`` model name (only used when *method* is
        ``"transformer"``).
    **sklearn_kwargs
        Extra keyword arguments forwarded to the scikit-learn vectorizer
        (ignored for transformer method).
    """

    def __init__(
        self,
        method: Literal["bow", "tfidf", "transformer"] = "tfidf",
        transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        **sklearn_kwargs,
    ) -> None:
        if method not in ("bow", "tfidf", "transformer"):
            raise ValueError(f"method must be 'bow', 'tfidf', or 'transformer', got '{method}'")

        self.method = method
        self.transformer_model_name = transformer_model
        self._st_model = None

        if method == "bow":
            self._vectorizer = CountVectorizer(**sklearn_kwargs)
        elif method == "tfidf":
            self._vectorizer = TfidfVectorizer(**sklearn_kwargs)
        else:
            self._vectorizer = None

    @property
    def _sentence_transformer(self):
        """Lazy-load the sentence-transformers model."""
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.transformer_model_name)
        return self._st_model

    def fit(self, texts: list[str]) -> TextVectorizer:
        """Fit the vectorizer on *texts* (no-op for transformer method)."""
        if self._vectorizer is not None:
            self._vectorizer.fit(texts)
        return self

    def transform(self, texts: list[str]) -> np.ndarray | spmatrix:
        """Transform *texts* into a feature matrix.

        Returns a sparse matrix for BoW/TF-IDF and a dense ndarray for
        transformer embeddings.
        """
        if self.method == "transformer":
            return self.embed(texts)
        return self._vectorizer.transform(texts)

    def fit_transform(self, texts: list[str]) -> np.ndarray | spmatrix:
        """Fit and transform in a single step."""
        if self.method == "transformer":
            return self.embed(texts)
        return self._vectorizer.fit_transform(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Generate dense embeddings via ``sentence-transformers``."""
        return self._sentence_transformer.encode(texts, convert_to_numpy=True)

    def get_feature_names(self) -> list[str] | None:
        """Return feature names for BoW/TF-IDF, or ``None`` for transformer."""
        if self._vectorizer is not None:
            return self._vectorizer.get_feature_names_out().tolist()
        return None

    def __repr__(self) -> str:
        return f"TextVectorizer(method={self.method!r})"
