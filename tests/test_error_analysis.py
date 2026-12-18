import json
import re
import tempfile
import unittest
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import pytest

from ddk.trajectory import scalar_features
from scripts.error_analysis import (
    RUN, build_candidates, choose_examples, confidence_quartiles, display_question, dropped_answer_run, example_tables,
    feature_records, keep_review_notes, longest_nonfinal_run, main, plot_examples, review_counts, review_rows, text_sha256,
)
from precision_fixtures import RUN_NAME, edit_json, write_outputs

# token 2 is the accepted answer of every fixture question and token 5 is a generic opener
TOKENS = {1: "Answer", 2: "Reference", 3: "Other", 4: "Thing", 5: "The"}


def decode(token):
    return TOKENS[token]


class ErrorAnalysisTests(unittest.TestCase):
    def fixture(self):
        answers, features, scores, layers = [], [], [], []
        sequences = [[1, 1, 1, 1], [2, 3, 4, 1], [2, 2, 2, 1], [2, 1, 1, 1]]
        for i in range(8):
            key = {"run_id": RUN, "question_id": f"q{i}", "split": "test",
                   "sample_idx": 0, "correct_strict": int(i == 7)}
            answers.append({**key, "precision": "fp16", "question": f"Question {i}?",
                            "extracted_answer": "Answer", "aliases": ["Reference"],
                            "first_content_token_idx": 0, "answer_token_start": 0, "answer_token_end": 1,
                            "correct_lenient": key["correct_strict"]})
            top = sequences[i % len(sequences)]
            probs = [.1, .2, .3, .4 + (i // 2) * .1]
            for layer, (token, prob) in enumerate(zip(top, probs), 1):
                layers.append({"run_id": RUN, "question_id": key["question_id"], "sample_idx": 0,
                               "answer_token_index": 0, "layer": layer, "top_token_id": token,
                               "final_top_token_id": top[-1], "p_final_token": prob,
                               "entropy_resid": .1, "entropy_attn": .1, "entropy_mlp": .1})
            for variant in ("first_content", "aggregate"):
                features.append({**key, "variant": variant, "status": "ok", "token_index": 0,
                                 "final_conf": probs[-1], **scalar_features(top),
                                 **{f"traj_{j:02d}": p for j, p in enumerate(probs, 1)}})
            scores.append({**key, "variant": "aggregate", "feature_set": "selected",
                           "risk": .1 * i, "status": "ok"})
        return tuple(pd.DataFrame(x) for x in (answers, features, scores, layers))

    def test_quartile_denominator_and_ties(self):
        a, f, s, _ = self.fixture()
        _, records, _, traj, meta = feature_records(a, f, s.iloc[::-1], a.question_id.tolist())
        q, wrong = confidence_quartiles(records[records.correct_strict == 0], traj)
        self.assertEqual(q.n.tolist(), [2, 2, 2, 1])
        self.assertEqual(q.n.sum(), 7)
        self.assertEqual(meta["n_wrong_total"], 7)
        selected = review_rows(wrong, traj, meta["variant"])
        self.assertEqual(selected.question_id.tolist(), ["q0", "q1", "q6"])
        self.assertTrue(selected.review_status.eq("pending").all())

    def test_trace_examples_and_pdf(self):
        a, f, s, layers = self.fixture()
        a, records, first, traj, _ = feature_records(a, f, s, a.question_id.tolist())
        candidates, traces = build_candidates(a, first, layers.iloc[::-1], traj, decode)
        cases, token_rows = example_tables(choose_examples(candidates), a, records, traces, decode)
        self.assertEqual(cases.example.tolist(), ["early_convergence", "late_convergence", "overturned_run"])
        self.assertEqual(cases.question_id.nunique(), 3)
        self.assertEqual(cases.answer_run_length.iloc[-1], 3)
        self.assertEqual(cases.answer_run_token.iloc[-1], "Reference")
        self.assertEqual(cases.final_token.tolist(), ["Answer"] * 3)
        self.assertEqual(token_rows.top_token.iloc[-4:].tolist(), ["Reference"] * 3 + ["Answer"])
        self.assertEqual(len(token_rows), 12)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "examples.pdf"
            plot_examples(cases, token_rows, file)
            self.assertTrue(file.read_bytes().startswith(b"%PDF"))

    def test_overturned_run(self):
        self.assertEqual(longest_nonfinal_run([2, 2, 2, 1]), (3, 1, 3))
        self.assertEqual(longest_nonfinal_run([1, 1]), (0, None, None))
        # with a choice of tokens, a longer run of another token does not count
        self.assertEqual(longest_nonfinal_run([5, 5, 5, 2, 2, 1], {2}), (2, 4, 5))

    def test_reject_misaligned_scores(self):
        a, f, s, _ = self.fixture()
        s.loc[0, "correct_strict"] = 1
        with self.assertRaisesRegex(ValueError, "correct_strict differs"):
            feature_records(a, f, s, a.question_id.tolist())

    def test_reject_invalid_cache(self):
        a, f, s, layers = self.fixture()
        a, _, first, traj, _ = feature_records(a, f, s, a.question_id.tolist())
        layers.loc[0, "p_final_token"] = .9
        with self.assertRaisesRegex(ValueError, "differs from saved features"):
            build_candidates(a, first, layers, traj, decode)


def wrong_answer(**changes):
    fields = {"correct_lenient": 0, "answer_token_start": 0, "answer_token_end": 1, "aliases": ["Reference"]}
    return pd.Series({**fields, **changes})


def test_a_generic_opener_is_not_a_dropped_answer():
    # this is what the first version of the figure showed, 27 layers of "The"
    assert dropped_answer_run(wrong_answer(), [5, 5, 5, 1], decode) == (0, None, None)
    assert dropped_answer_run(wrong_answer(), [5, 2, 2, 1], decode) == (2, 2, 3)


@pytest.mark.parametrize("changes", [{"correct_lenient": 1}, {"answer_token_end": 2}])
def test_right_or_longer_answers_are_not_dropped_answers(changes):
    assert dropped_answer_run(wrong_answer(**changes), [5, 2, 2, 1], decode) == (0, None, None)


def test_no_overturned_example_is_claimed_without_a_dropped_answer():
    rows = []
    for number in range(3):
        rows.append({"question_id": f"q{number}", "d": 0.2 * number, "f": 1.0, "answer_run_length": 1})
    with pytest.raises(ValueError, match="held and dropped"):
        choose_examples(pd.DataFrame(rows))


def many_questions(count=60):
    """both variants and the risk disagree on the order of the answers, and one record failed"""
    rng = np.random.default_rng(3)
    answers = []
    features = []
    scores = []
    for number in range(count):
        key = {"run_id": RUN, "question_id": f"q{number:02d}", "split": "test", "sample_idx": 0,
               "correct_strict": int(number % 5 == 0)}
        answers.append({**key, "precision": "fp16", "question": "?", "extracted_answer": f"a{number}",
                        "aliases": ["Reference"], "correct_lenient": key["correct_strict"]})
        status = "non_finite" if number == 1 else "ok"
        for variant in ("first_content", "aggregate"):
            row = {**key, "variant": variant, "status": status, "token_index": 0}
            for name in ("final_conf", "d", "f", "r", "traj_01", "traj_02"):
                row[name] = float(rng.uniform()) if status == "ok" else np.nan
            features.append(row)
        risk = float(rng.uniform()) if status == "ok" else np.nan
        scores.append({**key, "variant": "aggregate", "feature_set": "selected", "risk": risk, "status": status})
    return pd.DataFrame(answers), pd.DataFrame(features), pd.DataFrame(scores)


def test_quartiles_and_review_rows_by_hand():
    answers, features, scores = many_questions()
    _, records, _, traj, meta = feature_records(answers, features, scores.iloc[::-1], answers.question_id.tolist())
    assert meta["n_wrong_total"] == 48 and meta["n_wrong_eligible"] == 47 and meta["n_scored"] == 59
    assert meta["selected_status_counts"] == {"ok": 59, "non_finite": 1}

    # the frozen variant's values, sorted by confidence and not by risk
    aggregate = features[(features.variant == "aggregate") & (features.status == "ok")]
    by_hand = aggregate[aggregate.correct_strict == 0].merge(scores[["question_id", "risk"]], on="question_id")
    by_hand = by_hand.sort_values("final_conf").reset_index(drop=True)
    quartiles, wrong = confidence_quartiles(records[records.correct_strict == 0], traj)
    assert quartiles.n.tolist() == [12, 12, 12, 11]
    start = 0
    for row in quartiles.to_dict("records"):
        group = by_hand.iloc[start:start + row["n"]]
        start += row["n"]
        for name in ("final_conf", "d", "f", "r", "risk", "traj_01"):
            assert row[f"mean_{name}"] == pytest.approx(group[name].mean())

    reviewed = review_rows(wrong, traj, meta["variant"])
    expected = by_hand.question_id.tolist()[:10] + by_hand.question_id.tolist()[::-1][:10]
    assert reviewed.question_id.tolist() == expected
    # percentiles are over every scored answer, right ones included
    scored = scores[scores.status == "ok"].set_index("question_id").risk
    for row in reviewed.to_dict("records"):
        assert row["risk_percentile"] == pytest.approx((scored <= row["risk"]).mean())


@pytest.mark.parametrize("table, column, value, message", [
    ("scores", "status", "empty_answer", "statuses differ"),
    ("scores", "run_id", "another_run", "run_id differs"),
    ("answers", "precision", "int8", "Expected FP16"),
])
def test_inputs_that_do_not_belong_together_are_refused(table, column, value, message):
    answers, features, scores = many_questions()
    changed = {"answers": answers, "scores": scores}[table]
    changed.loc[5, column] = value
    with pytest.raises(ValueError, match=message):
        feature_records(answers, features, scores, answers.question_id.tolist())


def test_answers_must_cover_the_test_split():
    answers, features, scores = many_questions()
    with pytest.raises(ValueError, match="fixed test split"):
        feature_records(answers, features, scores, [*answers.question_id.tolist()[1:], "q99"])


def test_a_rerun_keeps_the_review_notes(tmp_path):
    answers, features, scores = many_questions()
    _, records, _, traj, meta = feature_records(answers, features, scores, answers.question_id.tolist())
    _, wrong = confidence_quartiles(records[records.correct_strict == 0], traj)
    rows = review_rows(wrong, traj, meta["variant"])
    path = tmp_path / "reviewed_errors.csv"
    # nothing to keep yet
    assert keep_review_notes(rows, path).review_status.eq("pending").all()
    noted = rows.copy()
    noted["review_status"] = "human_confirmed"
    noted["review_note"] = "a note, with a comma"
    noted.to_csv(path, index=False)
    again = keep_review_notes(rows, path)
    assert again.review_note.eq("a note, with a comma").all() and again.review_status.eq("human_confirmed").all()
    with pytest.raises(ValueError, match="other rows"):
        keep_review_notes(rows.iloc[::-1], path)


def test_the_meta_counts_every_review_status():
    rows = pd.DataFrame({"review_status": ["pending", "human_confirmed", "pending"]})
    assert review_counts(rows) == {"pending": 2, "human_confirmed": 1}
    assert review_counts(rows.iloc[:0]) == {}


def test_the_committed_review_says_who_did_it():
    folder = Path(__file__).resolve().parents[1] / "results" / "error_analysis"
    rows = pd.read_csv(folder / "reviewed_errors.csv", keep_default_na=False)
    meta = json.loads((folder / "error_analysis_meta.json").read_text())
    assert len(rows) == 20 and rows.question_id.is_unique and rows.correct_strict.eq(0).all()
    # a person read every note after the two model checks
    assert meta["review_status"] == review_counts(rows) == {"ai_checked_twice_human_confirmed": 20}
    # each note says who drafted it and who checked it
    assert rows.review_note.str.endswith(
        "Drafted by a language model from the references and checked by an author.").all()
    # two of the 20 strict failures are right answers, and both are high confidence ones
    right = rows[rows.review_note.str.startswith("Likely strict-grading artifact")]
    assert right.question_id.tolist() == ["tc_954", "qg_3921"] and right.quartile.eq(4).all()
    assert rows.review_note.str.startswith("Clear reference mismatch").sum() == 18
    assert "strict failures" in meta["quartile_rule"] and "strict failures" in meta["review_selection"]
    # one note quotes a novel's author, so the check names the phrase
    assert rows.review_note.str.count("checked by an author").eq(1).all()
    assert not rows.review_note.str.contains("human|person|by hand").any()


def test_the_figure_shows_a_stored_question_without_its_csv_quotes():
    stored = '"When MGM adopted ""Leo the Lion"", what motto?"'
    assert display_question(stored) == 'When MGM adopted "Leo the Lion", what motto?'
    # quotes that only open the question, or a lone quote inside, are part of the text
    for text in ('"Hampsteads" is slang for what?', '"A" or "B"', "A plain question?", '"', ""):
        assert display_question(text) == text


def test_the_numbers_in_the_notes_match_their_rows():
    folder = Path(__file__).resolve().parents[1] / "results" / "error_analysis"
    for row in pd.read_csv(folder / "reviewed_errors.csv", keep_default_na=False).to_dict("records"):
        quoted = re.findall(r"L(\d+)=(\d\.\d+)", row["review_note"])
        assert len(quoted) == 4
        for layer, value in quoted:
            assert f"{row[f'traj_{layer}']:.3f}" == value
        assert f"risk rank {row['risk_percentile']:.1%} of" in row["review_note"]


def test_the_committed_results_come_from_the_committed_script():
    root = Path(__file__).resolve().parents[1]
    meta = json.loads((root / "results" / "error_analysis" / "error_analysis_meta.json").read_text())
    # an edit to the script needs a rerun, since the meta text comes from it
    assert meta["script_sha256"] == text_sha256(root / "scripts" / "error_analysis.py")


@pytest.mark.parametrize("column", ["extracted_answer", "reference_aliases", "trace_observation"])
def test_notes_about_an_older_trace_are_not_kept(tmp_path, column):
    answers, features, scores = many_questions()
    _, records, _, traj, meta = feature_records(answers, features, scores, answers.question_id.tolist())
    _, wrong = confidence_quartiles(records[records.correct_strict == 0], traj)
    rows = review_rows(wrong, traj, meta["variant"])
    rows["review_note"] = "a note that quotes the trace"
    rows.to_csv(tmp_path / "reviewed_errors.csv", index=False)
    changed = rows.copy()
    changed.loc[changed.index[2], column] = "something else"
    with pytest.raises(ValueError, match=f"{column} differs"):
        keep_review_notes(changed, tmp_path / "reviewed_errors.csv")


@pytest.mark.parametrize("folder, file, change, message", [
    ("outputs", "manifest.json", lambda data: data.update(grader_version="v1"), "graded with v1"),
    ("features", "features_meta.json", lambda data: data["source"].update(model_revision="9" * 40), "differ in model_revision"),
])
def test_the_script_refuses_files_that_do_not_belong_together(tmp_path, monkeypatch, folder, file, change, message):
    root = write_outputs(tmp_path / "outputs_root", precisions=("fp16",))
    edit_json(root / folder / RUN_NAME.format("fp16") / file, change)
    monkeypatch.setattr(sys, "argv", ["error_analysis.py", "--outputs-root", str(root), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match=message):
        main()
    assert not (tmp_path / "out").exists()


def test_the_script_refuses_risks_from_another_detector(tmp_path, monkeypatch):
    root = write_outputs(tmp_path / "outputs_root", precisions=("fp16",))
    path = root / "features" / RUN_NAME.format("fp16") / "heldout_scores.parquet"
    scores = pd.read_parquet(path)
    scores["risk"] = scores["risk"] * 0.9
    scores.to_parquet(path, index=False)
    monkeypatch.setattr(sys, "argv", ["error_analysis.py", "--outputs-root", str(root), "--out-dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="60 saved risks"):
        main()


def test_the_script_hash_ignores_windows_line_endings(tmp_path):
    (tmp_path / "unix.py").write_bytes(b"a = 1\nb = 2\n")
    (tmp_path / "windows.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert text_sha256(tmp_path / "unix.py") == text_sha256(tmp_path / "windows.py")


if __name__ == "__main__":
    unittest.main()
