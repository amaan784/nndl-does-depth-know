import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ddk.trajectory import scalar_features
from scripts.error_analysis import (
    RUN, build_candidates, choose_examples, confidence_quartiles, example_tables,
    feature_records, longest_nonfinal_run, plot_examples, review_rows,
)


class ErrorAnalysisTests(unittest.TestCase):
    def fixture(self):
        answers, features, scores, layers = [], [], [], []
        sequences = [[1, 1, 1, 1], [2, 3, 4, 1], [2, 2, 2, 1], [2, 1, 1, 1]]
        for i in range(8):
            key = {"run_id": RUN, "question_id": f"q{i}", "split": "test",
                   "sample_idx": 0, "correct_strict": int(i == 7)}
            answers.append({**key, "precision": "fp16", "question": f"Question {i}?",
                            "extracted_answer": "Answer", "aliases": ["Reference"],
                            "first_content_token_idx": 0})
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
        candidates, traces = build_candidates(a, first, layers.iloc[::-1], traj)
        cases, token_rows = example_tables(choose_examples(candidates), a, records, traces)
        self.assertEqual(cases.example.tolist(), ["early_convergence", "late_convergence", "overturned_run"])
        self.assertEqual(cases.question_id.nunique(), 3)
        self.assertEqual(cases.nonfinal_run_length.iloc[-1], 3)
        self.assertEqual(len(token_rows), 12)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "examples.pdf"
            plot_examples(cases, token_rows, file)
            self.assertTrue(file.read_bytes().startswith(b"%PDF"))

    def test_overturned_run(self):
        self.assertEqual(longest_nonfinal_run([2, 2, 2, 1]), (3, 1, 3))
        self.assertEqual(longest_nonfinal_run([1, 1]), (0, None, None))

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
            build_candidates(a, first, layers, traj)


if __name__ == "__main__":
    unittest.main()
