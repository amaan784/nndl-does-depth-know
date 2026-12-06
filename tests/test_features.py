"""question-level records and the three token-position variants"""

import pandas as pd
import pytest

from ddk.features import (
    VARIANTS,
    build_feature_table,
    feature_columns,
    feature_families,
    selected_tokens,
    status_counts,
    variants_side_by_side,
)
from trace_fixtures import answer_row, layer_rows, small_cache


def record(table, question_id, variant):
    rows = table[(table["question_id"] == question_id) & (table["variant"] == variant)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_ex01_matches_the_worked_example():
    answers, token_layers = small_cache()
    table = build_feature_table(answers, token_layers)
    ex01 = record(table, "ex01", "first_content")
    assert [ex01["traj_01"], ex01["traj_02"], ex01["traj_03"]] == pytest.approx([0.20, 0.55, 0.80])
    assert ex01["final_conf"] == pytest.approx(0.80)
    assert ex01["f"] == 1
    assert ex01["d"] == pytest.approx(2 / 3)


def test_single_token_answer_gives_the_same_record_for_every_variant():
    answers, token_layers = small_cache()
    table = build_feature_table(answers, token_layers)
    columns = feature_columns(3)
    first = record(table, "ex01", "first_content")[columns].astype(float)
    for variant in ("last_token", "aggregate"):
        other = record(table, "ex01", variant)[columns].astype(float)
        assert other.tolist() == pytest.approx(first.tolist())


def test_multi_token_selectors_pick_different_rows():
    answers, token_layers = small_cache()
    table = build_feature_table(answers, token_layers)
    first = record(table, "ex03", "first_content")
    last = record(table, "ex03", "last_token")
    aggregate = record(table, "ex03", "aggregate")
    # the article is skipped, so the first content token is index 1
    assert first["token_index"] == 1
    assert last["token_index"] == 2
    assert pd.isna(aggregate["token_index"])
    assert first["final_conf"] == pytest.approx(0.6)
    assert last["final_conf"] == pytest.approx(0.9)
    assert aggregate["final_conf"] == pytest.approx((0.3 + 0.6 + 0.9) / 3)
    assert aggregate["n_tokens"] == 3
    print(variants_side_by_side(table, "ex03"))


def test_shuffled_cache_gives_the_same_table():
    answers, token_layers = small_cache()
    expected = build_feature_table(answers, token_layers)
    shuffled = token_layers.sample(frac=1.0, random_state=11)
    result = build_feature_table(answers, shuffled)
    pd.testing.assert_frame_equal(result, expected)


def test_one_record_per_answer_and_variant():
    answers, token_layers = small_cache()
    table = build_feature_table(answers, token_layers)
    assert len(table) == len(answers) * len(VARIANTS)
    assert table.groupby(["question_id", "variant"]).size().eq(1).all()


def test_missing_content_token_only_blocks_the_first_content_variant():
    answers = pd.DataFrame([answer_row("ex04", 0, 1, None, trace_status="no_content_token")])
    token_layers = layer_rows("ex04", 0, [3, 3], [0.5, 0.6])
    table = build_feature_table(answers, token_layers)
    assert record(table, "ex04", "first_content")["status"] == "no_content_token"
    assert pd.isna(record(table, "ex04", "first_content")["final_conf"])
    assert record(table, "ex04", "last_token")["status"] == "ok"
    assert record(table, "ex04", "aggregate")["status"] == "ok"


def test_empty_answer_has_a_reason_and_no_features():
    answers = pd.DataFrame(
        [answer_row("ex01", 0, 1, 0), answer_row("ex05", 0, 0, None, trace_status="empty_answer")]
    )
    _, token_layers = small_cache()
    table = build_feature_table(answers, token_layers)
    empty = table[table["question_id"] == "ex05"]
    assert set(empty["status"]) == {"empty_answer"}
    assert empty["final_conf"].isna().all()


def test_incomplete_trace_is_recorded_not_dropped():
    answers, token_layers = small_cache()
    # drop layer 2 of the first content token in ex03
    broken = token_layers[~((token_layers["question_id"] == "ex03")
                            & (token_layers["answer_token_index"] == 1)
                            & (token_layers["layer"] == 2))]
    table = build_feature_table(answers, broken)
    assert record(table, "ex03", "first_content")["status"] == "missing_layers"
    assert record(table, "ex03", "aggregate")["status"] == "missing_layers"
    assert record(table, "ex03", "last_token")["status"] == "ok"


def test_missing_token_rows_are_recorded():
    answers, token_layers = small_cache()
    without_ex01 = token_layers[token_layers["question_id"] != "ex01"]
    table = build_feature_table(answers, without_ex01, num_layers=3)
    assert set(table[table["question_id"] == "ex01"]["status"]) == {"missing_token_rows"}


def test_status_counts_give_explicit_denominators():
    answers = pd.DataFrame([answer_row("ex01", 0, 1, 0), answer_row("ex04", 0, 1, None)])
    token_layers = pd.concat([layer_rows("ex01", 0, [1, 2], [0.4, 0.7]),
                              layer_rows("ex04", 0, [1, 1], [0.6, 0.6])], ignore_index=True)
    counts = status_counts(build_feature_table(answers, token_layers))
    first = counts[counts["variant"] == "first_content"].set_index("status")["records"]
    assert first.to_dict() == {"no_content_token": 1, "ok": 1}


def test_repeated_answer_rows_are_rejected():
    answers, token_layers = small_cache()
    doubled = pd.concat([answers, answers.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="repeat"):
        build_feature_table(doubled, token_layers)


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        selected_tokens(answer_row("ex01", 0, 1, 0), "middle_token")


def test_families_cover_every_feature_column_once():
    families = feature_families(4)
    assert families["trajectory"] == ["traj_01", "traj_02", "traj_03", "traj_04"]
    columns = feature_columns(4)
    assert len(columns) == len(set(columns)) == 1 + 4 * 4 + 3
