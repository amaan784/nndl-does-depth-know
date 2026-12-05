"""Answer extraction, normalization and alias matching.

Strict grade: the normalized extracted answer equals a normalized alias.
Lenient grade: a normalized alias appears as a whole-word span inside the normalized
answer. The lenient rule is a candidate until the failure audit (PR 10) freezes it.
Strict grades are always kept.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass

from ddk.prompting import apply_stop_rule

GRADER_VERSION = "v1"

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}
_ANSWER_PREFIX = re.compile(r"^\s*(final\s+)?answer\s*[:\-]\s*", re.IGNORECASE)
_WRAPPING = "\"'`*_ "


def normalize(text: str) -> str:
    """Lowercase, fold accents, drop punctuation and articles, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def extract_answer(raw_output: str) -> str:
    """Model output to answer text: stop rule, strip an 'Answer:' prefix, wrapping quotes and a final period."""
    text = apply_stop_rule(raw_output).strip()
    text = _ANSWER_PREFIX.sub("", text)
    text = text.strip(_WRAPPING)
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1]
    return text.strip(_WRAPPING)


def alias_list(answer: dict) -> list[str]:
    """Accepted answers for a TriviaQA record: the canonical value plus its aliases, deduplicated in order."""
    out: list[str] = []
    for a in [answer["value"], *answer.get("aliases", [])]:
        if a and a not in out:
            out.append(a)
    return out


def is_gradable(aliases: list[str]) -> bool:
    """False when every alias normalizes to empty (for example TriviaQA qf_1637, whose value is '(a')."""
    return any(normalize(a) for a in aliases)


@dataclass(frozen=True)
class Grade:
    extracted_answer: str
    normalized_answer: str
    matched_alias: str | None  # original alias text that matched (strict first, else lenient)
    correct_strict: int
    correct_lenient: int


def _contains_span(haystack: str, needle: str) -> bool:
    return bool(needle) and re.search(rf"(?<!\S){re.escape(needle)}(?!\S)", haystack) is not None


def grade(raw_output: str, aliases: list[str]) -> Grade:
    if not aliases:
        raise ValueError("no aliases to grade against")
    extracted = extract_answer(raw_output)
    norm = normalize(extracted)
    pairs = [(a, normalize(a)) for a in aliases]

    if norm:
        for alias, na in pairs:
            if na and norm == na:
                return Grade(extracted, norm, alias, 1, 1)
        # Lenient: longest alias first, so the reported match is the most specific one.
        for alias, na in sorted(pairs, key=lambda p: -len(p[1])):
            if _contains_span(norm, na):
                return Grade(extracted, norm, alias, 0, 1)
    return Grade(extracted, norm, None, 0, 0)
