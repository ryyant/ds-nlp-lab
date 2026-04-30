"""Composable NLP preprocessing pipeline."""

from __future__ import annotations

from typing import Any

from basic_nlp.cleaner import TextCleaner
from basic_nlp.normalizer import TextNormalizer
from basic_nlp.stopwords import StopwordRemover
from basic_nlp.tokenizer import Tokenizer

_STEP_FACTORIES: dict[str, Any] = {
    "clean": TextCleaner,
    "tokenize": Tokenizer,
    "remove_stopwords": StopwordRemover,
    "stem": lambda: TextNormalizer(stemmer="snowball"),
    "lemmatize": TextNormalizer,
}

_STEP_METHODS: dict[str, str] = {
    "clean": "clean",
    "tokenize": "word_tokenize",
    "remove_stopwords": "remove",
    "stem": "stem",
    "lemmatize": "lemmatize",
}

AVAILABLE_STEPS = tuple(_STEP_METHODS)


class NLPPipeline:
    """Chains multiple preprocessing steps into a single callable pipeline.

    Steps can be specified by name (uses built-in defaults) or as
    ``(name, instance)`` tuples for full control over configuration.

    Built-in step names
    -------------------
    ``"clean"`` -- :class:`~basic_nlp.cleaner.TextCleaner`
    ``"tokenize"`` -- :class:`~basic_nlp.tokenizer.Tokenizer`
    ``"remove_stopwords"`` -- :class:`~basic_nlp.stopwords.StopwordRemover`
    ``"stem"`` -- :class:`~basic_nlp.normalizer.TextNormalizer` (Snowball)
    ``"lemmatize"`` -- :class:`~basic_nlp.normalizer.TextNormalizer`

    Example::

        pipe = NLPPipeline(["clean", "tokenize", "remove_stopwords", "lemmatize"])
        result = pipe.run("Some <b>HTML</b> text to process!")
    """

    def __init__(
        self,
        steps: list[str | tuple[str, Any]] | None = None,
    ) -> None:
        if steps is None:
            steps = ["clean", "tokenize", "remove_stopwords", "lemmatize"]

        self._steps: list[tuple[str, Any]] = []
        for step in steps:
            if isinstance(step, str):
                if step not in _STEP_METHODS:
                    raise ValueError(
                        f"Unknown step '{step}'. Available: {list(_STEP_METHODS)}"
                    )
                self._steps.append((step, _STEP_FACTORIES[step]()))
            else:
                name, instance = step
                self._steps.append((name, instance))

    @property
    def step_names(self) -> list[str]:
        """Ordered list of step names in this pipeline."""
        return [name for name, _ in self._steps]

    def run(self, text: str) -> Any:
        """Run all steps sequentially, piping each output to the next step."""
        result: Any = text
        for name, instance in self._steps:
            method_name = _STEP_METHODS.get(name)
            if method_name is None:
                raise RuntimeError(f"No method mapping for step '{name}'")
            result = getattr(instance, method_name)(result)
        return result

    def run_batch(self, texts: list[str]) -> list[Any]:
        """Apply :meth:`run` to every string in *texts*."""
        return [self.run(t) for t in texts]

    def __repr__(self) -> str:
        return f"NLPPipeline(steps={self.step_names})"
