"""Sentiment analysis using HuggingFace transformers."""

from __future__ import annotations


class SentimentAnalyzer:
    """Sentiment analysis via a HuggingFace transformers pipeline.

    Default model: ``distilbert-base-uncased-finetuned-sst-2-english``.
    The model is loaded lazily on first use.

    Parameters
    ----------
    model : str
        HuggingFace model identifier for sentiment classification.
    """

    def __init__(
        self,
        model: str = "distilbert-base-uncased-finetuned-sst-2-english",
    ) -> None:
        self.model_name = model
        self._pipeline = None

    @property
    def _hf_pipeline(self):
        """Lazy-load the HuggingFace sentiment pipeline."""
        if self._pipeline is None:
            from transformers import pipeline
            self._pipeline = pipeline("sentiment-analysis", model=self.model_name)
        return self._pipeline

    def analyze(self, text: str) -> dict:
        """Return ``{'label': ..., 'score': ...}`` for a single text."""
        return self._hf_pipeline(text, truncation=True)[0]

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        """Return a list of ``{'label': ..., 'score': ...}`` dicts."""
        return self._hf_pipeline(texts, truncation=True)

    def __repr__(self) -> str:
        return f"SentimentAnalyzer(model={self.model_name!r})"
