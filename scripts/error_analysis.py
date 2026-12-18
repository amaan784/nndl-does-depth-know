"""CPU-only strict-failure quartiles and illustrative traces from saved Qwen FP16 results.

A strict failure is an answer the strict rule marks wrong. About one in ten is right in other words
(data/audit_summary.json, from fit and val), so the tables do not call them errors.

The example figure names tokens, so the run's tokenizer is read from the Hugging Face cache or hub.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.grading import grade
from ddk.precision_eval import check_run, check_saved_risks
from ddk.scorer import load_frozen
from ddk.trajectory import scalar_features, trace_from_rows

RUN = "qwen25-1.5b_fp16_test_tuned"


def aligned(frame, answers, name):
    if frame.question_id.isna().any() or frame.question_id.duplicated().any():
        raise ValueError(f"{name}: expected one row per question")
    if set(frame.question_id) != set(answers.index):
        raise ValueError(f"{name}: question IDs differ from answers")
    result = frame.set_index("question_id").reindex(answers.index)
    for column in ("run_id", "split", "sample_idx", "correct_strict"):
        if not result[column].eq(answers[column]).fillna(False).all():
            raise ValueError(f"{name}: {column} differs from answers")
    return result


def trajectory_columns(features):
    columns = sorted((c for c in features if re.fullmatch(r"traj_\d+", c)),
                     key=lambda c: int(c.split("_")[-1]))
    if not columns or [int(c.split("_")[-1]) for c in columns] != list(range(1, len(columns) + 1)):
        raise ValueError("Expected consecutive trajectory layers starting with layer 1")
    return columns


def confidence_quartiles(wrong, traj_cols):
    """Rank-based bins, ascending confidence; split ties by ascending question ID."""
    if len(wrong) < 4:
        raise ValueError("Too few eligible wrong answers for four quartiles")
    wrong = wrong.sort_values(["final_conf", "question_id"], kind="stable").copy()
    wrong["quartile"] = np.repeat(np.arange(1, 5), [len(x) for x in np.array_split(np.arange(len(wrong)), 4)])
    rows = []
    for q, group in wrong.groupby("quartile", sort=True):
        row = {"quartile": int(q), "n": len(group),
               "confidence_min": float(group.final_conf.min()),
               "confidence_max": float(group.final_conf.max())}
        for c in ["final_conf", "d", "f", "r", "risk", *traj_cols]:
            row[f"mean_{c}"] = float(group[c].mean())
        rows.append(row)
    return pd.DataFrame(rows), wrong


def alias_text(aliases):
    if isinstance(aliases, str):
        return aliases
    return json.dumps([str(x) for x in aliases], ensure_ascii=False)


def review_rows(wrong, traj_cols, variant):
    low = wrong[wrong.quartile == 1].head(10)
    high = wrong[wrong.quartile == 4].sort_values(["final_conf", "question_id"],
                                                 ascending=[False, True]).head(10)
    rows = pd.concat([low, high]).copy()
    rows["reference_aliases"] = rows.aliases.map(alias_text)
    rows["feature_variant"] = variant
    rows["trace_observation"] = [
        f"d={d:.3f}, f={f:.2f}, r={r:.3f}; final confidence={c:.4f}; "
        f"frozen error-risk percentile={p:.1%}"
        for d, f, r, c, p in zip(rows.d, rows.f, rows.r, rows.final_conf, rows.risk_percentile)
    ]
    rows["review_status"] = "pending"
    rows["review_note"] = ""
    return rows[["question_id", "quartile", "question", "extracted_answer", "reference_aliases",
                 "correct_strict", "feature_variant", "final_conf", "d", "f", "r", "risk",
                 "risk_percentile", *traj_cols, "trace_observation", "review_status", "review_note"]]


def keep_review_notes(rows, path):
    """carry the notes of an earlier run over, or refuse when they are about other rows"""
    if not path.exists():
        return rows
    old = pd.read_csv(path, dtype={"question_id": str}, keep_default_na=False)
    if old.review_status.eq("pending").all() and old.review_note.eq("").all():
        return rows
    # the notes quote the trace and the accepted answers, so those must be the same too
    for column in ("question_id", "extracted_answer", "reference_aliases", "trace_observation"):
        if old[column].tolist() != rows[column].tolist():
            raise ValueError(f"{path} holds review notes about other rows ({column} differs), move it away first")
    rows = rows.copy()
    rows["review_status"] = old.review_status.to_numpy()
    rows["review_note"] = old.review_note.to_numpy()
    return rows


def review_counts(rows):
    """how many rows have each review status, so the meta cannot claim another one"""
    counts = {}
    for status in rows.review_status:
        counts[status] = counts.get(status, 0) + 1
    return counts


def accepted_tokens(top_tokens, aliases, decode):
    """top tokens other than the final one whose text alone is an accepted answer"""
    accepted = set()
    for token in set(top_tokens) - {top_tokens[-1]}:
        if grade(decode(token), list(aliases)).correct_strict:
            accepted.add(token)
    return accepted


def longest_nonfinal_run(top_tokens, allowed=None):
    """Inclusive 1-indexed boundaries of the longest run whose token is not the final winner.

    with allowed given, only runs of those tokens count
    """
    best = (0, None, None)
    start = 0
    for end in range(1, len(top_tokens) + 1):
        if end == len(top_tokens) or top_tokens[end] != top_tokens[start]:
            counts = allowed is None or top_tokens[start] in allowed
            if counts and top_tokens[start] != top_tokens[-1] and end - start > best[0]:
                best = (end - start, start + 1, end)
            start = end
    return best


def choose_examples(candidates):
    """Pick distinct, deterministic extreme cases; these illustrate rather than estimate prevalence."""
    if len(candidates) < 3:
        raise ValueError("Need at least three valid first-content traces")
    overturned = candidates[candidates.answer_run_length >= 2].sort_values(
        ["answer_run_length", "d", "question_id"], ascending=[False, False, True])
    if overturned.empty:
        raise ValueError("No accepted answer was held and dropped; cannot claim an overturned example")
    overturned = overturned.iloc[0]
    rest = candidates[candidates.question_id != overturned.question_id]
    early = rest.sort_values(["d", "f", "question_id"]).iloc[0]
    late = rest[rest.question_id != early.question_id].sort_values(
        ["d", "f", "question_id"], ascending=[False, False, True]).iloc[0]
    if not early.d < late.d:
        raise ValueError("No distinct early and late convergence depths")
    return [("early_convergence", early), ("late_convergence", late), ("overturned_run", overturned)]


def feature_records(answers, features, scores, expected_ids):
    if answers.question_id.isna().any() or answers.question_id.duplicated().any():
        raise ValueError("Expected unique answer question IDs")
    a = answers.set_index("question_id")
    if len(expected_ids) != len(set(expected_ids)) or set(a.index) != set(expected_ids):
        raise ValueError("Answers do not match the fixed test split")
    if not (a["run_id"].eq(RUN).all() and a["split"].eq("test").all()
            and a.precision.eq("fp16").all() and a.correct_strict.isin([0, 1]).all()):
        raise ValueError("Expected FP16 tuned Qwen test answers with valid labels")
    s = aligned(scores, a, "scores")
    if s.variant.isna().any() or s.feature_set.isna().any() or s.variant.nunique() != 1 or s.feature_set.nunique() != 1:
        raise ValueError("Expected one frozen detector signature")
    variant, feature_set = s.variant.iloc[0], s.feature_set.iloc[0]
    f = aligned(features[features.variant == variant], a, "selected features")
    first = aligned(features[features.variant == "first_content"], a, "first-content features")
    traj_cols = trajectory_columns(features)
    if not f.status.eq(s.status).fillna(False).all():
        raise ValueError("Feature and scorer statuses differ")
    columns = ["final_conf", "d", "f", "r", *traj_cols]
    valid = f.status.eq("ok")
    if not np.isfinite(f.loc[valid, columns].to_numpy(dtype=float)).all() or not np.isfinite(s.loc[valid, "risk"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite eligible features or risk")
    records = a.join(f[columns]).join(s[["risk"]])
    records = records.loc[valid].reset_index()
    records["risk_percentile"] = records.risk.rank(method="average", pct=True)
    status_counts = f.status.value_counts(dropna=False).to_dict()
    first_counts = first.status.value_counts(dropna=False).to_dict()
    meta = {"variant": str(variant), "feature_set": str(feature_set),
            "n_test": len(a), "n_wrong_total": int(a.correct_strict.eq(0).sum()),
            "n_wrong_eligible": int(records.correct_strict.eq(0).sum()),
            "n_scored": len(records), "selected_status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "first_content_status_counts": {str(k): int(v) for k, v in first_counts.items()}}
    return a, records, first, traj_cols, meta


def wrong_one_token(answer):
    """an answer of one token that is wrong under the lenient rule too"""
    return bool(answer.answer_token_end - answer.answer_token_start == 1 and not answer.correct_lenient)


def dropped_answer_run(answer, top_tokens, decode):
    """longest run of an accepted one-token answer that a wrong one-token answer replaced

    both answers are whole tokens, so the trace compares two complete answers. a generic opener
    such as "The" never counts
    """
    if not wrong_one_token(answer):
        return (0, None, None)
    return longest_nonfinal_run(top_tokens, accepted_tokens(top_tokens, answer.aliases, decode))


def build_candidates(a, first, layers, traj_cols, decode):
    valid = first[first.status == "ok"]
    if valid.empty:
        raise ValueError("No eligible first-content traces")
    keys = a.loc[valid.index, ["run_id", "sample_idx", "first_content_token_idx"]].reset_index()
    if keys.first_content_token_idx.isna().any() or not np.array_equal(
        keys.first_content_token_idx.to_numpy(dtype=int), valid.token_index.to_numpy(dtype=int)
    ):
        raise ValueError("First-content token indices disagree")
    keys = keys.rename(columns={"first_content_token_idx": "answer_token_index"})
    selected = layers.merge(keys, on=["run_id", "question_id", "sample_idx", "answer_token_index"],
                            how="inner", validate="many_to_one")
    rows, traces = [], {}
    for qid, group in selected.groupby("question_id", sort=False):
        trace = trace_from_rows(group, len(traj_cols))
        scalars = scalar_features(trace.top_tokens)
        if not np.allclose([scalars[c] for c in ("d", "f", "r")], valid.loc[qid, ["d", "f", "r"]].to_numpy(dtype=float)) or not np.allclose(
            trace.p_final, valid.loc[qid, traj_cols].to_numpy(dtype=float)
        ):
            raise ValueError(f"{qid}: reconstructed first-content trace differs from saved features")
        length, start, end = dropped_answer_run(a.loc[qid], trace.top_tokens, decode)
        held_token = decode(trace.top_tokens[start - 1]) if length else ""
        rows.append({"question_id": qid, **scalars, "final_conf": trace.final_confidence,
                     "answer_token_index": int(group.answer_token_index.iloc[0]),
                     "final_token": decode(trace.top_tokens[-1]),
                     "wrong_one_token": wrong_one_token(a.loc[qid]), "answer_run_length": length,
                     "answer_run_start": start, "answer_run_end": end, "answer_run_token": held_token})
        traces[qid] = trace
    if set(traces) != set(valid.index):
        raise ValueError("Missing eligible first-content cache traces")
    return pd.DataFrame(rows), traces


def example_tables(examples, a, records, traces, decode):
    case_rows, layer_rows = [], []
    risk_by_id = records.set_index("question_id")["risk"]
    for kind, row in examples:
        qid = row.question_id
        answer = a.loc[qid]
        trace = traces[qid]
        case_rows.append({"example": kind, **row.to_dict(), "question": answer.question,
                          "extracted_answer": answer.extracted_answer,
                          "reference_aliases": alias_text(answer.aliases),
                          "correct_strict": int(answer.correct_strict),
                          # d, f, r and final_conf are the first content token's, this is the answer's
                          "aggregate_risk": risk_by_id.get(qid, np.nan)})
        for layer, (top, prob) in enumerate(zip(trace.top_tokens, trace.p_final), 1):
            layer_rows.append({"example": kind, "question_id": qid,
                               "answer_token_index": int(row.answer_token_index), "layer": layer,
                               "top_token_id": top, "top_token": decode(top),
                               "final_top_token_id": trace.top_tokens[-1],
                               "top_matches_final": int(top == trace.top_tokens[-1]), "p_final_token": prob})
    return pd.DataFrame(case_rows), pd.DataFrame(layer_rows)


def display_question(text):
    """a question as the figure shows it, without the csv-style quotes some trivia questions carry"""
    inner = text[1:-1]
    # wrapped in quotes, with every inner quote doubled
    if len(text) >= 2 and text.startswith('"') and text.endswith('"') and '"' not in inner.replace('""', ""):
        return inner.replace('""', '"')
    return text


def plot_examples(cases, layer_rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = []
    for row in cases.itertuples(index=False):
        text = f"{row.example.replace('_', ' ').title()} | {row.question_id} | {'correct' if row.correct_strict else 'incorrect'}"
        titles.append(text + "\n" + textwrap.fill(f"Q: {display_question(row.question)}", 95) + "\n"
                      + textwrap.fill(f"A: {row.extracted_answer}", 95)
                      + f"\nd={row.d:.3f}, f={row.f:.0f}, r={row.r:.3f}, final top token '{row.final_token}'")
    fig, axes = plt.subplots(3, 1, figsize=(9, max(10, 7 + 0.27 * sum(t.count("\n") for t in titles))),
                             constrained_layout=True)
    for ax, row, title in zip(axes, cases.itertuples(index=False), titles):
        t = layer_rows[layer_rows.question_id == row.question_id]
        ax.plot(t.layer, t.p_final_token, color="black", linewidth=1.3)
        match = t[t.top_matches_final == 1]
        ax.scatter(match.layer, match.p_final_token, color="black", s=12, label="Top token equals final top")
        ax.axvline(round(row.d * len(t)), color="0.4", linestyle="--", label="Final convergence layer")
        if row.example == "overturned_run":
            label = f"Top token is '{row.answer_run_token}', an accepted answer"
            # every such layer, since the token can come back after its longest run
            for layer in t.layer[t.top_token == row.answer_run_token]:
                ax.axvspan(layer - .5, layer + .5, color="0.8", alpha=.6, linewidth=0, label=label)
                label = None
        ax.set(title=title, ylabel="P(final top token)", xlabel="Layer", ylim=(0, 1.03),
               xlim=(0.5, len(t) + 0.5))
        ax.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("Qwen2.5-1.5B FP16 | TriviaQA test | tuned lens, first-content token", fontsize=12)
    fig.savefig(destination)
    plt.close(fig)


def check_inputs(root, features, scores):
    """refuse a run, features or scores that do not belong to the frozen detector"""
    manifest = json.loads((root / "outputs" / RUN / "manifest.json").read_text())
    features_meta = json.loads((root / "features" / RUN / "features_meta.json").read_text())
    frozen = load_frozen(root / "frozen" / "qwen25-1.5b" / "frozen_config.yaml")
    check_run(manifest, features_meta, RUN, "fp16")
    check_saved_risks(frozen, features, features_meta, scores)
    return manifest


def token_decoder(manifest):
    """text of one token, from the tokenizer revision the run used"""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["model_name"], revision=manifest["tokenizer_revision"])
    texts = {}

    def decode(token):
        if token not in texts:
            texts[token] = tokenizer.decode([token])
        return texts[token]

    return decode


def text_sha256(path):
    """hash of a text file with unix line endings, so windows gives the same one"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parents[1] / "data/splits.csv")
    args = parser.parse_args()
    run_dir = args.outputs_root / "outputs" / RUN
    feature_dir = args.outputs_root / "features" / RUN
    paths = [run_dir / "answers.parquet", feature_dir / "features.parquet",
             feature_dir / "heldout_scores.parquet", run_dir / "token_layers.parquet"]
    answers, features, scores = (pd.read_parquet(p) for p in paths[:3])
    decode = token_decoder(check_inputs(args.outputs_root, features, scores))
    layers = pd.read_parquet(paths[3], columns=["run_id", "question_id", "sample_idx",
        "answer_token_index", "layer", "top_token_id", "final_top_token_id", "p_final_token",
        "entropy_resid", "entropy_attn", "entropy_mlp"])
    splits = pd.read_csv(args.splits, dtype={"question_id": str})
    expected = splits.loc[splits["split"] == "test", "question_id"].tolist()
    a, records, first, trajectory, meta = feature_records(answers, features, scores, expected)
    quartiles, wrong = confidence_quartiles(records[records.correct_strict == 0], trajectory)
    reviewed = keep_review_notes(review_rows(wrong, trajectory, meta["variant"]), args.out_dir / "reviewed_errors.csv")
    candidates, traces = build_candidates(a, first, layers, trajectory, decode)
    cases, example_layers = example_tables(choose_examples(candidates), a, records, traces, decode)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quartiles.to_csv(args.out_dir / "error_quartiles.csv", index=False)
    reviewed.to_csv(args.out_dir / "reviewed_errors.csv", index=False)
    cases.to_csv(args.out_dir / "example_cases.csv", index=False)
    example_layers.to_csv(args.out_dir / "example_trajectories.csv", index=False)
    plot_examples(cases, example_layers, args.out_dir / "example_trajectories.pdf")
    paths += [run_dir / "manifest.json", feature_dir / "features_meta.json",
              args.outputs_root / "frozen" / "qwen25-1.5b" / "frozen_config.yaml"]
    meta.update({"model": "Qwen2.5-1.5B-Instruct", "precision": "fp16", "dataset": "TriviaQA",
                 "split": "test", "grading": "correct_strict", "example_variant": "first_content",
                 "quartile_rule": "Sort eligible strict failures by final confidence then question ID; split into four near-equal rank bins; ties may cross boundaries",
                 "review_selection": "10 lowest and 10 highest confidence strict failures, ties by question ID",
                 "review_status": review_counts(reviewed), "n_review_candidates": len(reviewed),
                 "example_rule": "Longest run of an accepted one-token answer later replaced by a wrong one-token answer, then distinct earliest and latest final convergence",
                 "n_example_candidates": len(candidates),
                 # the overturned example is drawn from the second count, out of the first
                 "n_wrong_one_token_answers": int(candidates.wrong_one_token.sum()),
                 "n_dropped_answers": int((candidates.answer_run_length >= 1).sum()), "source_hashes": {
                     p.relative_to(args.outputs_root).as_posix(): sha256(p) for p in paths},
                 "splits_sha256": sha256(args.splits), "script_sha256": text_sha256(Path(__file__)),
                 "python": platform.python_version(), "platform": platform.platform(),
                 "numpy": np.__version__, "pandas": pd.__version__,
                 "runtime_seconds": round(time.monotonic() - start, 3), "seed": None})
    (args.out_dir / "error_analysis_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Variant: {meta['variant']}; wrong eligible: {meta['n_wrong_eligible']}/{meta['n_wrong_total']}")
    print(quartiles[[c for c in quartiles.columns if not c.startswith("mean_traj_")]].to_string(index=False))
    print(cases[["example", "question_id", "correct_strict", "d", "f", "r", "final_token", "answer_run_token"]].to_string(index=False))
    print(f"Saved {len(reviewed)} review cases, {reviewed.review_note.ne('').sum()} with notes, and 3 example traces to {args.out_dir}")


if __name__ == "__main__":
    main()
