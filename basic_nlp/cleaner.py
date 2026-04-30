"""Text cleaning utilities for raw text preprocessing."""

from __future__ import annotations

import re
import unicodedata


class TextCleaner:
    """Cleans raw text by stripping HTML, URLs, emails, special characters,
    and normalizing unicode / whitespace.

    Parameters
    ----------
    lowercase : bool
        Convert text to lowercase.
    remove_html : bool
        Strip HTML tags.
    remove_urls : bool
        Strip ``http(s)://`` and ``www.`` URLs.
    remove_emails : bool
        Strip email addresses.
    remove_numbers : bool
        Strip standalone numbers.
    remove_special_chars : bool
        Strip non-alphanumeric characters (except whitespace).
    normalize_unicode : bool
        Apply NFKD unicode normalization.
    """

    _HTML_TAG = re.compile(r"<[^>]+>")
    _URL = re.compile(r"https?://\S+|www\.\S+")
    _EMAIL = re.compile(r"\S+@\S+\.\S+")
    _NUMBER = re.compile(r"\b\d+\b")
    _SPECIAL_CHAR = re.compile(r"[^a-zA-Z0-9\s]")
    _WHITESPACE = re.compile(r"\s+")

    def __init__(
        self,
        lowercase: bool = True,
        remove_html: bool = True,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_numbers: bool = False,
        remove_special_chars: bool = True,
        normalize_unicode: bool = True,
    ) -> None:
        self.lowercase = lowercase
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_numbers = remove_numbers
        self.remove_special_chars = remove_special_chars
        self.normalize_unicode = normalize_unicode

    def clean(self, text: str) -> str:
        """Apply all enabled cleaning steps to *text* and return the result."""
        if self.normalize_unicode:
            text = unicodedata.normalize("NFKD", text)
        if self.remove_html:
            text = self._HTML_TAG.sub(" ", text)
        if self.remove_urls:
            text = self._URL.sub(" ", text)
        if self.remove_emails:
            text = self._EMAIL.sub(" ", text)
        if self.remove_numbers:
            text = self._NUMBER.sub(" ", text)
        if self.remove_special_chars:
            text = self._SPECIAL_CHAR.sub(" ", text)
        if self.lowercase:
            text = text.lower()
        return self._WHITESPACE.sub(" ", text).strip()

    def clean_batch(self, texts: list[str]) -> list[str]:
        """Apply :meth:`clean` to every string in *texts*."""
        return [self.clean(t) for t in texts]

    def __repr__(self) -> str:
        flags = ", ".join(
            name for name in (
                "lowercase", "remove_html", "remove_urls", "remove_emails",
                "remove_numbers", "remove_special_chars", "normalize_unicode",
            )
            if getattr(self, name)
        )
        return f"TextCleaner({flags})"
