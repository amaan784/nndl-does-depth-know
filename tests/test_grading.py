import pytest

import json
from pathlib import Path

from ddk.grading import alias_list, extract_answer, extract_span, grade, is_gradable, normalize
from ddk.prompting import apply_stop_rule, build_messages

FIXTURES = Path(__file__).parent / "fixtures"


# --- normalize -------------------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Paris", "paris"),
        ("  The   Eiffel Tower ", "eiffel tower"),
        ("A Tale of Two Cities", "tale of two cities"),
        ("Hitler's", "hitlers"),
        ("Pelé", "pele"),
        ("Saint-Exupéry", "saintexupery"),
        ("Ørsted", "orsted"),
        ("Łódź", "lodz"),
        ("Æthelred", "aethelred"),
        ("Straße", "strasse"),
        ("“Octopussy”", "octopussy"),
        ("U.S.A.", "usa"),
        ("theatre", "theatre"),  # article only removed as a whole word
        ("", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


# --- extraction and stop rule ----------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Paris", "Paris"),
        (" Paris.", "Paris"),
        ("Answer: Paris", "Paris"),
        ("final answer - Paris", "Paris"),
        ('"Paris"', "Paris"),
        ("**Paris**", "Paris"),
        ("Paris\nThe capital of France is Paris.", "Paris"),
        ("Washington, D.C.", "Washington, D.C"),
        ("Wait...", "Wait..."),
        ("", ""),
        ("\nParis", "Paris"),  # leading blank lines are skipped
        ("\n\n  Paris\nmore", "Paris"),
        ("The answer is Paris.", "Paris"),
        ("The answer is: Paris", "Paris"),
        ("**Answer:** Paris", "Paris"),
        ("1. Paris", "Paris"),
        ("1984.", "1984"),
        ("Answer Me", "Answer Me"),  # a title, not a prefix
    ],
)
def test_extract_answer(raw, expected):
    assert extract_answer(raw) == expected


def test_stop_rule():
    assert apply_stop_rule("Rome\nMilan") == "Rome"
    assert apply_stop_rule("Rome") == "Rome"
    assert apply_stop_rule("\n  Rome\n") == "Rome"


@pytest.mark.parametrize("raw", ["Paris", " Paris.", "\n**Answer:** Paris\nmore", "The answer is \"Paris\"."])
def test_extract_span_indexes_raw_output(raw):
    start, end = extract_span(raw)
    assert raw[start:end] == extract_answer(raw) == "Paris"


# --- grading ---------------------------------------------------------------

def test_ex01_fixture():
    ex = json.loads((FIXTURES / "ex01.json").read_text())
    g = grade(ex["raw_output"], ex["aliases"])
    exp = ex["expected"]
    assert list(extract_span(ex["raw_output"])) == exp["extract_span"]
    assert (g.extracted_answer, g.matched_alias, g.match_type, g.correct_strict, g.correct_lenient) == (
        exp["extracted_answer"], exp["matched_alias"], exp["match_type"], exp["correct_strict"], exp["correct_lenient"]
    )


def test_matches_non_first_alias_and_reports_original_text():
    g = grade("Under water.", ["Underwater", "Under water", "Undersea"])
    assert g.correct_strict == 1
    assert g.matched_alias == "Under water"


def test_article_and_case_insensitive():
    assert grade("the beatles", ["The Beatles"]).correct_strict == 1


def test_wrong_answer():
    g = grade("Lyon", ["Paris"])
    assert (g.correct_strict, g.correct_lenient, g.matched_alias) == (0, 0, None)


def test_lenient_whole_word_span_only():
    g = grade("Paris France", ["Paris"])
    assert (g.correct_strict, g.correct_lenient, g.matched_alias, g.match_type) == (0, 1, "Paris", "lenient")
    assert grade("Parisian", ["Paris"]).correct_lenient == 0


@pytest.mark.parametrize(
    "raw, aliases",
    [
        ("Paris, Lyon, or Marseille", ["Lyon"]),  # list
        ("I don't know, maybe Paris or London", ["London"]),  # hedge
        ("Not Paris", ["Paris"]),  # negation
        ("Paris or Rome", ["Rome"]),
        ("Probably Lyon", ["Lyon"]),
        ("Chapter 14", ["14"]),  # alias too short for span matching
        ("Yes, Paris", ["Yes"]),
        ("It was in the year of the great storm in Paris", ["Paris"]),  # too many extra words
    ],
)
def test_lenient_rejects_hedges_lists_and_short_aliases(raw, aliases):
    g = grade(raw, aliases)
    assert (g.correct_strict, g.correct_lenient) == (0, 0)


def test_strict_still_matches_short_alias_exactly():
    assert grade("14", ["14"]).correct_strict == 1


@pytest.mark.parametrize(
    "raw, alias",
    [
        ("Saint-Exupéry", "Saint Exupery"),
        ("rock-and-roll", "rock and roll"),
        ("AC/DC", "AC DC"),
        ("twenty four", "Twenty-four"),
        ("Hitlers", "Hitler's"),
    ],
)
def test_punctuation_as_delete_or_space(raw, alias):
    assert grade(raw, [alias]).correct_strict == 1


@pytest.mark.parametrize("raw", ["Paris. It is the capital of France.", "Paris. The city of light"])
def test_first_sentence_candidate(raw):
    g = grade(raw, ["Paris"])
    assert g.correct_strict == 1


def test_abbreviation_period_not_a_sentence_break():
    assert grade("St. Louis", ["St Louis"]).correct_strict == 1
    assert grade("Washington, D.C.", ["Washington DC"]).correct_strict == 1


def test_lenient_prefers_longest_alias():
    g = grade("It was David Seville", ["David", "David Seville"])
    assert g.matched_alias == "David Seville"


def test_empty_output_is_incorrect():
    g = grade("", ["Paris"])
    assert (g.correct_strict, g.correct_lenient) == (0, 0)


def test_alias_normalizing_to_empty_never_matches():
    assert grade("Paris", ["The", "Paris"]).matched_alias == "Paris"
    assert grade("something", ["!!!"]).correct_lenient == 0


def test_no_aliases_rejected():
    with pytest.raises(ValueError):
        grade("Paris", [])


def test_alias_list_from_triviaqa_record():
    answer = {"value": "David Seville", "aliases": ["David Seville", "Ross Bagdasarian"]}
    assert alias_list(answer) == ["David Seville", "Ross Bagdasarian"]


def test_real_triviaqa_style_record():
    answer = {"value": "Hitler", "aliases": ["Adolf Hitler", "Hitlerian", "HitlerAdolf"]}
    assert grade("Adolf Hitler.", alias_list(answer)).correct_strict == 1
    assert grade("Hitler", alias_list(answer)).matched_alias == "Hitler"


# --- prompt ----------------------------------------------------------------

def test_build_messages():
    msgs = build_messages("  What is the capital of France? ")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "Question: What is the capital of France?"


def test_build_messages_rejects_empty():
    with pytest.raises(ValueError):
        build_messages("   ")


def test_is_gradable():
    assert is_gradable(["(a", "Paris"])
    assert not is_gradable(["(a", "The", "!!!"])
