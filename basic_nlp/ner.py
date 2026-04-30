"""Named Entity Recognition via spaCy or HuggingFace transformers."""

from __future__ import annotations

from typing import Literal


class NERExtractor:
    """Named Entity Recognition using spaCy or a HuggingFace transformer.

    The transformer backend uses ``dslim/bert-base-NER`` by default.
    Both backends are loaded lazily on first use.

    Parameters
    ----------
    backend : ``"spacy"`` | ``"transformers"``
        Which NER engine to use.
    transformer_model : str
        HuggingFace model identifier (only used when *backend* is
        ``"transformers"``).
    """

    def __init__(
        self,
        backend: Literal["spacy", "transformers"] = "spacy",
        transformer_model: str = "dslim/bert-base-NER",
    ) -> None:
        if backend not in ("spacy", "transformers"):
            raise ValueError(f"backend must be 'spacy' or 'transformers', got '{backend}'")
        self.backend = backend
        self.transformer_model = transformer_model
        self._nlp = None
        self._hf_pipeline = None

    @property
    def _spacy_nlp(self):
        """Lazy-load the spaCy model."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm")
        return self._nlp

    @property
    def _transformer_pipeline(self):
        """Lazy-load the HuggingFace NER pipeline."""
        if self._hf_pipeline is None:
            from transformers import pipeline
            self._hf_pipeline = pipeline(
                "ner",
                model=self.transformer_model,
                aggregation_strategy="simple",
            )
        return self._hf_pipeline

    def extract(self, text: str) -> list[dict]:
        """Return entities as dicts with keys: ``text``, ``label``, ``start``, ``end``."""
        if self.backend == "transformers":
            return self._extract_transformers(text)
        return self._extract_spacy(text)

    def _extract_spacy(self, text: str) -> list[dict]:
        doc = self._spacy_nlp(text)
        return [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            }
            for ent in doc.ents
        ]

    def _extract_transformers(self, text: str) -> list[dict]:
        raw = self._transformer_pipeline(text)
        return [
            {
                "text": entity["word"],
                "label": entity["entity_group"],
                "start": entity["start"],
                "end": entity["end"],
            }
            for entity in raw
        ]

    def extract_batch(self, texts: list[str]) -> list[list[dict]]:
        """Apply :meth:`extract` to every string in *texts*."""
        return [self.extract(t) for t in texts]

    def __repr__(self) -> str:
        return f"NERExtractor(backend={self.backend!r})"
