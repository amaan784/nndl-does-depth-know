import unittest

import pandas as pd

from scripts.evaluate_precision import evaluate_precision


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


if __name__ == "__main__":
    unittest.main()
