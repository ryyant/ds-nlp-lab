"""Part-of-speech tagging using spaCy."""

from __future__ import annotations


class POSTagger:
    """Part-of-speech tagging powered by spaCy (lazy-loaded).

    Each token is annotated with its universal POS tag, fine-grained tag,
    and syntactic dependency label.
    """

    def __init__(self) -> None:
        self._nlp = None

    @property
    def _spacy_nlp(self):
        """Lazy-load a spaCy model with NER disabled."""
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_sm", disable=["ner"])
        return self._nlp

    def tag(self, text: str) -> list[tuple[str, str]]:
        """Return a list of ``(token, POS-tag)`` pairs."""
        doc = self._spacy_nlp(text)
        return [(token.text, token.pos_) for token in doc]

    def tag_detailed(self, text: str) -> list[dict]:
        """Return detailed POS info including fine-grained tag and dependency.

        Each dict contains keys: ``text``, ``pos``, ``tag``, ``dep``.
        """
        doc = self._spacy_nlp(text)
        return [
            {
                "text": token.text,
                "pos": token.pos_,
                "tag": token.tag_,
                "dep": token.dep_,
            }
            for token in doc
        ]

    def tag_batch(self, texts: list[str]) -> list[list[tuple[str, str]]]:
        """Apply :meth:`tag` to every string in *texts*."""
        return [self.tag(t) for t in texts]

    def __repr__(self) -> str:
        return "POSTagger()"
