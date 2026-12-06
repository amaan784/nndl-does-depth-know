"""paired bootstrap: same draws for every method, explicit skips, saved seed"""

import json
import math

import pytest

from ddk.bootstrap import paired_bootstrap

IDS = ["q1", "q2", "q3", "q4", "q5", "q6"]
CORRECT = [1, 1, 1, 0, 0, 0]
PERFECT = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
REVERSED = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
MIXED = [0.1, 0.8, 0.3, 0.7, 0.2, 0.9]


def test_same_seed_gives_the_same_result():
    risks = {"perfect": PERFECT, "mixed": MIXED}
    first = paired_bootstrap(IDS, CORRECT, risks, "perfect", seed=5, replicates=200)
    second = paired_bootstrap(IDS, CORRECT, risks, "perfect", seed=5, replicates=200)
    assert first.to_dict() == second.to_dict()


def test_identical_methods_have_a_zero_gap_in_every_draw():
    result = paired_bootstrap(IDS, CORRECT, {"a": MIXED, "b": list(MIXED)}, "a", seed=1, replicates=300)
    gap = result.differences.iloc[0]
    assert (gap["point"], gap["low"], gap["high"]) == (0.0, 0.0, 0.0)


def test_paired_gap_is_exact_when_one_method_always_wins():
    # perfect scores 1 and reversed scores 0 on every draw that holds both classes
    result = paired_bootstrap(IDS, CORRECT, {"reversed": REVERSED, "perfect": PERFECT}, "reversed",
                              seed=2, replicates=300)
    gap = result.differences.set_index("method").loc["perfect"]
    assert (gap["point"], gap["low"], gap["high"]) == (1.0, 1.0, 1.0)
    estimates = result.estimates.set_index("method")
    assert estimates.loc["perfect", "point"] == 1.0
    assert estimates.loc["reversed", "high"] == 0.0


def test_single_class_draws_are_skipped_and_counted():
    result = paired_bootstrap(["a", "b", "c"], [1, 1, 0], {"m": [0.1, 0.2, 0.9]}, "m", seed=0, replicates=200)
    assert result.skipped_single_class > 0
    assert result.used + result.skipped_single_class == 200


def test_all_one_class_gives_nan_everywhere():
    result = paired_bootstrap(["a", "b"], [1, 1], {"m": [0.1, 0.2]}, "m", seed=0, replicates=50)
    assert result.used == 0
    row = result.estimates.iloc[0]
    assert math.isnan(row["point"]) and math.isnan(row["low"]) and math.isnan(row["high"])


def test_result_saves_seed_and_replicates_as_json():
    result = paired_bootstrap(IDS, CORRECT, {"perfect": PERFECT, "mixed": MIXED}, "perfect",
                              seed=9, replicates=100)
    saved = json.loads(json.dumps(result.to_dict()))
    assert saved["seed"] == 9 and saved["replicates"] == 100
    assert saved["differences"][0]["method"] == "mixed"


@pytest.mark.parametrize(
    "ids,risks,reference,replicates,message",
    [
        (["a", "a", "b"], {"m": [0.1, 0.2, 0.3]}, "m", 10, "unique"),
        (["a", "b", "c"], {"m": [0.1, 0.2, 0.3]}, "other", 10, "reference"),
        (["a", "b", "c"], {"m": [0.1, 0.2]}, "m", 10, "same length"),
        (["a", "b", "c"], {"m": [0.1, 0.2, 0.3]}, "m", 0, "replicates"),
        ([], {"m": []}, "m", 10, "no questions"),
    ],
)
def test_invalid_inputs_are_rejected(ids, risks, reference, replicates, message):
    labels = [1, 0, 1][: len(ids)]
    with pytest.raises(ValueError, match=message):
        paired_bootstrap(ids, labels, risks, reference, seed=0, replicates=replicates)
