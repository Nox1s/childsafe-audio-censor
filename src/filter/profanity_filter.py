"""Morphological profanity detector with whitelist and custom dictionaries (RU / EN)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List, Sequence

from src.core.config import get_resource_path

_NON_WORD_RE = re.compile(r"[^\wа-яё]+", re.IGNORECASE)
_REPEATED_CHARS_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE)


def normalize_word(word: str) -> str:
    """Normalize a single token: lowercase, ё->е, strip punctuation."""
    cleaned = _NON_WORD_RE.sub("", word.lower()).replace("ё", "е")
    return cleaned.strip("_")


def collapse_repeats(word: str) -> str:
    """Collapse 3+ repeated characters (e.g. 'бляяяя' -> 'бля') to catch elongated speech."""
    return _REPEATED_CHARS_RE.sub(r"\1", word)


class ProfanityFilter:
    """Fast regex-based profanity filter with whitelist protection."""

    def __init__(
        self,
        languages: Sequence[str] = ("ru", "en"),
        custom_blacklist: Iterable[str] = (),
        custom_whitelist: Iterable[str] = (),
        config_dir: Path | None = None,
    ) -> None:
        self._patterns: List[re.Pattern[str]] = []
        self._whitelist: set[str] = set()
        self._custom_blacklist: set[str] = set()

        base_dir = config_dir or get_resource_path("config")
        for lang in languages:
            dict_path = base_dir / f"profanity_{lang}.json"
            if dict_path.exists():
                self._load_dictionary(dict_path)

        self.update_custom_lists(custom_blacklist, custom_whitelist)

    def _load_dictionary(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        for pattern in data.get("patterns", []):
            normalized_pattern = pattern.replace("ё", "е")
            self._patterns.append(re.compile(normalized_pattern, re.IGNORECASE))
        for safe_word in data.get("whitelist", []):
            norm = normalize_word(safe_word)
            if norm:
                self._whitelist.add(norm)

    def update_custom_lists(
        self,
        custom_blacklist: Iterable[str],
        custom_whitelist: Iterable[str],
    ) -> None:
        self._custom_blacklist = {
            normalize_word(w) for w in custom_blacklist if normalize_word(w)
        }
        for w in custom_whitelist:
            norm = normalize_word(w)
            if norm:
                self._whitelist.add(norm)

    def is_profane(self, word: str) -> bool:
        """Return True if the given word is considered profanity."""
        norm = normalize_word(word)
        if not norm or len(norm) < 3:
            return False

        collapsed = collapse_repeats(norm)

        # Explicit user blacklist takes precedence over default whitelist
        if norm in self._custom_blacklist or collapsed in self._custom_blacklist:
            return True

        # Safe whitelist check
        if norm in self._whitelist or collapsed in self._whitelist:
            return False

        for candidate in (norm, collapsed):
            for pattern in self._patterns:
                if pattern.search(candidate):
                    return True
        return False

    def find_profanity_in_text(self, text: str) -> List[str]:
        """Return a list of profane tokens found in a free-form text string."""
        if not text:
            return []
        matches: List[str] = []
        for raw_token in text.split():
            if self.is_profane(raw_token):
                matches.append(raw_token)
        return matches

    def find_profanity_in_vosk_words(self, words: Sequence[dict]) -> List[dict]:
        """Filter Vosk word-level result items (each containing 'word', 'start', 'end')."""
        detected: List[dict] = []
        for item in words:
            token = str(item.get("word", ""))
            if self.is_profane(token):
                detected.append(item)
        return detected
