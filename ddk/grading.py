"""Answer extraction, normalization and alias matching.

Strict grade: some candidate reading of the answer equals some alias after normalization.
Lenient grade: an alias appears as a whole-word span inside the answer, with guards
against hedges, lists and very short aliases. The lenient rule is a candidate until
the failure audit (PR 10) freezes it. Strict grades are always kept.

Normalization is applied in two modes, punctuation deleted ("ac/dc" -> "acdc") and
punctuation as a space ("ac/dc" -> "ac dc"), and a match in either mode counts. This
keeps "Hitler's" == "Hitlers" and "Saint-Exupery" == "Saint Exupery" both working.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass

from ddk.prompting import stop_span

GRADER_VERSION = "v2"

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—", "⁄"}
# Letters that NFKD does not decompose into an ASCII base.
_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ß": "ss",
                           "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "þ": "th", "Þ": "Th", "ı": "i"})

# Patterns are used with .match(text, pos), which anchors at pos, so no "^".
# "Answer: X", "**Answer:** X", "Final answer - X", "The answer is X", "The answer is: X".
# A separator (colon, dash or "is") is required so a title like "Answer Me" is left alone.
_ANSWER_PREFIX = re.compile(
    r"[\s*_]*(?:the\s+)?(?:final\s+)?answer(?:[\s*_]*[:\-]|\s+is\b\s*:?)[\s*_]*", re.IGNORECASE
)
_LIST_NUMBER = re.compile(r"\d+[.)]\s+(?=\D)")
_WRAPPING = "\"'`*_ "
# Sentence break: period after a word of 3+ letters, then space and a capital. Avoids "St. Louis", "D.C."
_SENTENCE_BREAK = re.compile(r"(?<=[A-Za-z]{3})\.\s+(?=[A-Z])")
_HEDGE = re.compile(r"\b(or|not|maybe|perhaps|possibly|probably|either|unsure|dont know|do not know)\b")
LENIENT_MIN_ALIAS_CHARS = 3
LENIENT_MAX_EXTRA_WORDS = 4


def normalize(text: str, punct_as_space: bool = False) -> str:
    """Lowercase, fold accents, drop punctuation and articles, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    sub = " " if punct_as_space else ""
    text = "".join(sub if ch in _PUNCT else ch for ch in text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _variants(text: str) -> set[str]:
    return {v for v in (normalize(text), normalize(text, punct_as_space=True)) if v}


def extract_span(raw_output: str) -> tuple[int, int]:
    """Character span [start, end) of the answer inside raw_output.

    Steps: first non-blank line, strip an answer prefix or list number, strip wrapping
    quotes or markdown, drop one trailing period.
    """
    start, end = stop_span(raw_output)

    def strip_wrapping():
        nonlocal start, end
        while start < end and raw_output[start] in _WRAPPING:
            start += 1
        while end > start and raw_output[end - 1] in _WRAPPING:
            end -= 1

    strip_wrapping()
    for pat in (_ANSWER_PREFIX, _LIST_NUMBER):
        m = pat.match(raw_output, start, end)
        if m:
            start = m.end()
    strip_wrapping()
    if end > start and raw_output[end - 1] == "." and raw_output[end - 2 : end] != "..":
        end -= 1
        strip_wrapping()
    return start, end


def extract_answer(raw_output: str) -> str:
    start, end = extract_span(raw_output)
    return raw_output[start:end]


def first_sentence(answer: str) -> str:
    """Answer text up to the first sentence break, for outputs like 'Paris. It is the capital.'"""
    return _SENTENCE_BREAK.split(answer, maxsplit=1)[0].strip(_WRAPPING + ".")


def alias_list(answer: dict) -> list[str]:
    """Accepted answers for a TriviaQA record: the canonical value plus its aliases, deduplicated in order."""
    out: list[str] = []
    for a in [answer["value"], *answer.get("aliases", [])]:
        if a and a not in out:
            out.append(a)
    return out


def is_gradable(aliases: list[str]) -> bool:
    """False when every alias normalizes to empty (for example TriviaQA qf_1637, whose value is '(a')."""
    return any(_variants(a) for a in aliases)


@dataclass(frozen=True)
class Grade:
    extracted_answer: str
    normalized_answer: str
    matched_alias: str | None  # original alias text that matched, see match_type
    match_type: str | None  # "strict", "lenient" or None. correct_strict == (match_type == "strict")
    correct_strict: int
    correct_lenient: int


def _contains_span(haystack: str, needle: str) -> bool:
    return re.search(rf"(?<!\S){re.escape(needle)}(?!\S)", haystack) is not None


def _lenient_ok(answer_raw: str, answer_norm: str, alias_norm: str) -> bool:
    if len(alias_norm) < LENIENT_MIN_ALIAS_CHARS:
        return False
    if "," in answer_raw or ";" in answer_raw or _HEDGE.search(normalize(answer_raw, punct_as_space=True)):
        return False
    if len(answer_norm.split()) - len(alias_norm.split()) > LENIENT_MAX_EXTRA_WORDS:
        return False
    return _contains_span(answer_norm, alias_norm)


def grade(raw_output: str, aliases: list[str]) -> Grade:
    if not aliases:
        raise ValueError("no aliases to grade against")
    extracted = extract_answer(raw_output)
    norm = normalize(extracted)
    alias_variants = [(a, _variants(a)) for a in aliases]

    candidates = [extracted]
    head = first_sentence(extracted)
    if head and head != extracted:
        candidates.append(head)

    for cand in candidates:
        cv = _variants(cand)
        for alias, av in alias_variants:
            if cv & av:
                return Grade(extracted, norm, alias, "strict", 1, 1)

    # Lenient: longest alias first, so the reported match is the most specific one.
    ranked = sorted(alias_variants, key=lambda p: -max((len(v) for v in p[1]), default=0))
    for alias, av in ranked:
        for v in av:
            for mode in (False, True):
                if _lenient_ok(extracted, normalize(extracted, punct_as_space=mode), v):
                    return Grade(extracted, norm, alias, "lenient", 0, 1)
    return Grade(extracted, norm, None, None, 0, 0)
