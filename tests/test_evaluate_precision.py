import json
import sys
import unittest

import numpy as np
import pandas as pd
import pytest

from ddk.bootstrap import paired_bootstrap
from precision_fixtures import RUN_NAME, edit_json, write_outputs
from scripts.evaluate_precision import evaluate_precision, main


class PrecisionReportTests(unittest.TestCase):
    def fixture(self):
        answers, scores = {}, {}
        ids = ["a", "b", "c", "d"]
        for p in ("fp16", "int8", "int4"):
            answers[p] = pd.DataFrame({
                "question_id": ids,
                "extracted_answer": ["A", "B", "C", "D" if p != "int4" else "E"],
                "correct_strict": [1, 0, 1, int(p != "int4")],
            })
            scores[p] = pd.DataFrame({
                "question_id": ids, "correct_strict": answers[p].correct_strict,
                "risk": [.1, .8, .2, .3], "split": "test", "status": "ok",
                "run_id": f"qwen25-1.5b_{p}_test_tuned",
                "variant": "aggregate", "feature_set": "selected",
            }).iloc[::-1]
        return answers, scores, ids

    def test_report_matches_and_bootstrap(self):
        answers, scores, ids = self.fixture()
        full, matched, meta = evaluate_precision(answers, scores, ids, replicates=20)
        self.assertEqual(full.same_answer_as_fp16_n.tolist(), [4, 4, 3])
        self.assertEqual(matched.matched_n.tolist(), [3, 3, 3])
        self.assertEqual(matched.auroc.tolist(), [1., 1., 1.])
        self.assertEqual(matched.auroc_delta.tolist(), [0., 0., 0.])
        self.assertEqual(meta["n_matched"], 3)
        again = evaluate_precision(answers, scores, ids, replicates=20)
        pd.testing.assert_frame_equal(matched, again[1])

    def test_rejects_mismatched_labels(self):
        answers, scores, ids = self.fixture()
        scores["int4"].loc[0, "correct_strict"] = 0
        with self.assertRaisesRegex(ValueError, "labels differ"):
            evaluate_precision(answers, scores, ids)

    def test_rejects_invalid_score(self):
        answers, scores, ids = self.fixture()
        scores["int8"].loc[0, "status"] = "non_finite"
        with self.assertRaisesRegex(ValueError, "invalid scores"):
            evaluate_precision(answers, scores, ids)

    def test_rejects_different_detector(self):
        answers, scores, ids = self.fixture()
        scores["int8"]["variant"] = "last_token"
        with self.assertRaisesRegex(ValueError, "same detector"):
            evaluate_precision(answers, scores, ids)


def noisy_inputs(count=90):
    """answers and scores in different row orders, with risks that only fit their own question"""
    rng = np.random.default_rng(7)
    ids = []
    words = []
    for number in range(count):
        ids.append(f"q{number:03d}")
        words.append(f"word {number}")
    labels = rng.integers(0, 2, size=count)
    answers = {}
    scores = {}
    for order, precision in enumerate(("fp16", "int8", "int4")):
        answers[precision] = pd.DataFrame({"question_id": ids, "extracted_answer": words, "correct_strict": labels})
        scores[precision] = pd.DataFrame({
            "question_id": ids, "correct_strict": labels, "risk": 0.5 - 0.2 * labels + rng.normal(0, 0.2, size=count),
            "split": "test", "status": "ok", "run_id": f"qwen25-1.5b_{precision}_test_tuned",
            "variant": "aggregate", "feature_set": "selected"}).sample(frac=1, random_state=order)
        answers[precision] = answers[precision].sample(frac=1, random_state=10 + order)
    return answers, scores, ids


def test_intervals_line_risks_up_by_question():
    answers, scores, ids = noisy_inputs()
    _, matched, _ = evaluate_precision(answers, scores, ids, replicates=40)
    order = answers["fp16"]["question_id"].tolist()
    risks = {}
    for precision in scores:
        risks[precision] = scores[precision].set_index("question_id").loc[order, "risk"].to_numpy()
    labels = answers["fp16"]["correct_strict"].to_numpy()
    expected = paired_bootstrap(order, labels, risks, "fp16", 0, 40)
    table = matched.set_index("precision")
    for row in expected.estimates.to_dict("records"):
        assert table.loc[row["method"], "auroc"] == pytest.approx(row["point"])
        assert table.loc[row["method"], "auroc_ci_low"] == pytest.approx(row["low"])
        assert table.loc[row["method"], "auroc_ci_high"] == pytest.approx(row["high"])
    for row in expected.differences.to_dict("records"):
        assert table.loc[row["method"], "delta_ci_low"] == pytest.approx(row["low"])
        assert table.loc[row["method"], "delta_ci_high"] == pytest.approx(row["high"])


def test_the_full_table_reports_the_detector_on_every_question():
    answers, scores, ids = noisy_inputs()
    # one int4 answer changes, so that question leaves the matched set but not the full one
    answers["int4"].loc[answers["int4"]["question_id"] == "q000", "extracted_answer"] = "other"
    full, matched, _ = evaluate_precision(answers, scores, ids, replicates=10)
    assert full["n"].tolist() == [90, 90, 90] and matched["matched_n"].tolist() == [89, 89, 89]
    assert full["auroc"].notna().all() and full["delta_ci_low"].notna().all()


@pytest.mark.parametrize("column, value, message", [
    ("run_id", "qwen25-1.5b_int8_test_tuned", "unexpected score run ID"),
    ("split", "val", "must be from test"),
])
def test_scores_of_another_run_or_split_are_refused(column, value, message):
    answers, scores, ids = noisy_inputs()
    scores["int4"][column] = value
    with pytest.raises(ValueError, match=message):
        evaluate_precision(answers, scores, ids, replicates=5)


def test_questions_other_than_the_split_s_are_refused():
    answers, scores, ids = noisy_inputs()
    with pytest.raises(ValueError, match="differ from expected"):
        evaluate_precision(answers, scores, [*ids[1:], "q999"], replicates=5)


def run_main(monkeypatch, root, out):
    monkeypatch.setattr(sys, "argv", ["evaluate_precision.py", "--outputs-root", str(root), "--out-dir", str(out),
                                      "--splits", str(root / "splits.csv")])
    main()


def test_the_script_writes_both_tables_and_hashes_what_it_read(tmp_path, monkeypatch):
    root = write_outputs(tmp_path / "outputs_root")
    run_main(monkeypatch, root, tmp_path / "out")
    full = pd.read_csv(tmp_path / "out" / "precision_full.csv")
    assert full["n"].tolist() == [60, 60, 60] and full["auroc"].notna().all()
    hashes = json.loads((tmp_path / "out" / "precision_meta.json").read_text())["source_file_sha256"]
    # the frozen file, and five files for each run, named the same way on every platform
    assert len(hashes) == 16 and "frozen/qwen25-1.5b/frozen_config.yaml" in hashes
    assert f"features/{RUN_NAME.format('int4')}/features.parquet" in hashes


@pytest.mark.parametrize("folder, file, change, message", [
    ("outputs", "manifest.json", lambda data: data.update(precision="fp16"), "the manifest says"),
    ("outputs", "manifest.json", lambda data: data.update(seed=1), "int4 and fp16 differ in seed"),
    ("features", "features_meta.json", lambda data: data["source"].update(lens_sha256="c" * 64), "different lens checkpoints"),
])
def test_the_script_refuses_files_that_do_not_belong_together(tmp_path, monkeypatch, folder, file, change, message):
    root = write_outputs(tmp_path / "outputs_root")
    edit_json(root / folder / RUN_NAME.format("int4") / file, change)
    with pytest.raises(ValueError, match=message):
        run_main(monkeypatch, root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_script_refuses_risks_from_another_detector(tmp_path, monkeypatch):
    root = write_outputs(tmp_path / "outputs_root")
    path = root / "features" / RUN_NAME.format("int8") / "heldout_scores.parquet"
    scores = pd.read_parquet(path)
    scores["risk"] = scores["risk"] * 0.9
    scores.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="60 saved risks"):
        run_main(monkeypatch, root, tmp_path / "out")


if __name__ == "__main__":
    unittest.main()
