import pytest

from ddk.grading import alias_list, extract_answer, grade, is_gradable, normalize
from ddk.prompting import apply_stop_rule, build_messages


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
        ("\nParis", ""),  # stop rule fires before any content
    ],
)
def test_extract_answer(raw, expected):
    assert extract_answer(raw) == expected


def test_stop_rule():
    assert apply_stop_rule("Rome\nMilan") == "Rome"
    assert apply_stop_rule("Rome") == "Rome"


# --- grading ---------------------------------------------------------------

def test_ex01_fixture():
    g = grade("Paris", ["Paris"])
    assert (g.extracted_answer, g.matched_alias, g.correct_strict, g.correct_lenient) == ("Paris", "Paris", 1, 1)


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
    g = grade("Paris, France", ["Paris"])
    assert (g.correct_strict, g.correct_lenient, g.matched_alias) == (0, 1, "Paris")
    assert grade("Parisian", ["Paris"]).correct_lenient == 0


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
