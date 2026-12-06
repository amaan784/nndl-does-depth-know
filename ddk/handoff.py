"""Check that a finished run can be used from its files alone, as the detector will use it.

Every check reads only answers.parquet, token_layers.parquet and manifest.json (plus the
tokenizer for the span checks). Nothing is regenerated.

  schema      documented columns present, key columns unique, Int64 first content index
  manifest    provenance fields present, grader, prompt and cache versions match this code
  regrade     every answer re-graded from raw_output and aliases reproduces the stored grade
  layers      each (answer, token) has exactly layers 1..L, rows exist for exactly the span tokens
  trace       a trajectory rebuilt from shuffled rows equals the one from ordered rows
  tokens      gen_token_id matches gen_token_ids, last layer top equals final_top_token_id
  spans       (tokenizer) span and first content token recomputed from the stored tokens match
  first       the first content token lies in the span and decodes to the first answer word

check_run returns a report with one entry per check: passed, number checked, and up to
five failing examples.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.config import CACHE_SCHEMA_VERSION
from ddk.grading import GRADER_VERSION, grade, normalize
from ddk.prompting import PROMPT_VERSION

ANSWER_COLUMNS = [
    "run_id", "question_id", "split", "sample_idx", "model_name", "model_revision", "precision", "prompt",
    "raw_output", "extracted_answer", "answer_char_start", "answer_char_end", "normalized_answer",
    "matched_alias", "match_type", "correct_strict", "correct_lenient", "gen_token_ids", "answer_token_start",
    "answer_token_end", "first_content_token_idx", "token_logprobs", "mean_answer_logprob",
    "question", "aliases", "prompt_token_ids", "stopped_by", "trace_status",
]
LAYER_COLUMNS = [
    "run_id", "question_id", "sample_idx", "answer_token_index", "layer", "lens", "gen_token_id",
    "final_top_token_id", "top_token_id", "p_top", "p_final_token", "p_gen_token",
    "entropy_resid", "entropy_attn", "entropy_mlp",
]
LAYER_KEY = ["run_id", "question_id", "sample_idx", "answer_token_index", "layer"]
TRACE_VALUES = ["top_token_id", "p_top", "p_final_token", "p_gen_token", "entropy_resid", "entropy_attn", "entropy_mlp"]
MANIFEST_FIELDS = [
    "run_id", "seed", "model_name", "model_revision", "tokenizer_revision", "precision", "num_layers",
    "dataset_revision", "splits_file_sha256", "cache_schema_version", "grader_version", "prompt_version",
    "git_commit", "lens", "batch_size", "generation_settings",
]
GRADE_FIELDS = ["extracted_answer", "normalized_answer", "matched_alias", "match_type", "correct_strict", "correct_lenient"]
SPAN_FIELDS = ["answer_token_start", "answer_token_end", "first_content_token_idx", "trace_status"]


def _result(name: str, checked: int, failures: list) -> dict:
    return {"check": name, "passed": not failures, "checked": int(checked), "failures": len(failures),
            "examples": [str(f) for f in failures[:5]]}


def _same(a, b) -> bool:
    if a is None or (isinstance(a, float) and np.isnan(a)) or a is pd.NA:
        return b is None or (isinstance(b, float) and np.isnan(b)) or b is pd.NA
    return a == b


def check_schema(answers: pd.DataFrame, layers: pd.DataFrame) -> dict:
    fails = [f"answers missing {c}" for c in ANSWER_COLUMNS if c not in answers]
    fails += [f"token_layers missing {c}" for c in LAYER_COLUMNS if c not in layers]
    if not fails:
        if answers.duplicated(["question_id", "sample_idx"]).any():
            fails.append("duplicate (question_id, sample_idx) in answers")
        if layers.duplicated(LAYER_KEY).any():
            fails.append(f"{int(layers.duplicated(LAYER_KEY).sum())} duplicate keys in token_layers")
        if str(answers["first_content_token_idx"].dtype) != "Int64":
            fails.append(f"first_content_token_idx is {answers['first_content_token_idx'].dtype}, not Int64")
        if answers["run_id"].nunique() != 1 or set(layers["run_id"]) - set(answers["run_id"]):
            fails.append("run_id differs between rows or files")
        if layers["lens"].nunique() > 1:
            fails.append(f"more than one lens in token_layers: {sorted(layers['lens'].unique())}")
    return _result("schema", len(answers) + len(layers), fails)


def check_manifest(man: dict, answers: pd.DataFrame, layers: pd.DataFrame) -> dict:
    fails = [f"missing {k}" for k in MANIFEST_FIELDS if k not in man]
    expected = {"grader_version": GRADER_VERSION, "prompt_version": PROMPT_VERSION,
                "cache_schema_version": CACHE_SCHEMA_VERSION}
    fails += [f"{k} is {man.get(k)}, this code is {v}" for k, v in expected.items() if k in man and man[k] != v]
    if "run_id" in man and set(answers["run_id"]) != {man["run_id"]}:
        fails.append("answers run_id differs from the manifest")
    if "lens" in man and len(layers) and set(layers["lens"]) != {man["lens"]}:
        fails.append(f"token_layers lens {sorted(set(layers['lens']))} differs from manifest {man['lens']}")
    if "model_revision" in man and set(answers["model_revision"]) != {man["model_revision"]}:
        fails.append("answers model_revision differs from the manifest")
    return _result("manifest", len(MANIFEST_FIELDS), fails)


def check_regrade(answers: pd.DataFrame) -> dict:
    fails = []
    for row in answers.itertuples(index=False):
        g = grade(row.raw_output, list(row.aliases))
        for f in GRADE_FIELDS:
            if not _same(getattr(g, f), getattr(row, f)):
                fails.append(f"{row.question_id}/{row.sample_idx} {f}: stored {getattr(row, f)!r}, regraded {getattr(g, f)!r}")
                break
    return _result("regrade", len(answers), fails)


def check_layers(answers: pd.DataFrame, layers: pd.DataFrame, num_layers: int) -> dict:
    """Rows exist for exactly the span tokens of each answer, each with layers 1..L once."""
    fails = []
    expected = set()
    for row in answers.itertuples(index=False):
        for j in range(int(row.answer_token_start), int(row.answer_token_end)):
            expected.add((row.question_id, int(row.sample_idx), j))
    per_token = layers.groupby(["question_id", "sample_idx", "answer_token_index"])["layer"]
    got = set()
    full = list(range(1, num_layers + 1))
    for key, ls in per_token:
        key = (key[0], int(key[1]), int(key[2]))
        got.add(key)
        if sorted(ls.tolist()) != full:
            fails.append(f"{key} has layers {sorted(ls.tolist())[:5]}..., expected 1..{num_layers}")
    fails += [f"{k} has no token_layers rows" for k in sorted(expected - got)]
    fails += [f"{k} has rows but is outside the answer span" for k in sorted(got - expected)]
    return _result("layers", len(expected), fails)


def trajectory(layers: pd.DataFrame, question_id: str, sample_idx: int, token_idx: int) -> pd.DataFrame:
    """One token's per-layer values, ordered by layer, from rows in any order."""
    t = layers[(layers.question_id == question_id) & (layers.sample_idx == sample_idx)
               & (layers.answer_token_index == token_idx)]
    return t.sort_values("layer").reset_index(drop=True)


def check_trace(layers: pd.DataFrame, seed: int = 0) -> dict:
    """Shuffle all rows, rebuild every trajectory by sorting on the key, compare to the original order."""
    if layers.empty:
        return _result("trace", 0, [])
    ordered = layers.sort_values(LAYER_KEY).reset_index(drop=True)
    shuffled = layers.sample(frac=1.0, random_state=seed)
    rebuilt = shuffled.sort_values(LAYER_KEY).reset_index(drop=True)
    fails = []
    for col in TRACE_VALUES + ["gen_token_id", "final_top_token_id"]:
        a, b = ordered[col].to_numpy(), rebuilt[col].to_numpy()
        if not np.array_equal(a, b):
            fails.append(f"{col} differs after shuffling")
    n_traces = ordered.groupby(["question_id", "sample_idx", "answer_token_index"]).ngroups
    return _result("trace", n_traces, fails)


def check_tokens(answers: pd.DataFrame, layers: pd.DataFrame, num_layers: int) -> dict:
    fails = []
    gen = {(r.question_id, int(r.sample_idx)): [int(t) for t in r.gen_token_ids] for r in answers.itertuples(index=False)}
    for r in layers[["question_id", "sample_idx", "answer_token_index", "gen_token_id"]].drop_duplicates().itertuples(index=False):
        ids = gen.get((r.question_id, int(r.sample_idx)))
        if ids is None or not (0 <= r.answer_token_index < len(ids)) or ids[r.answer_token_index] != r.gen_token_id:
            fails.append(f"{r.question_id}/{r.sample_idx} token {r.answer_token_index}: gen_token_id {r.gen_token_id} not in gen_token_ids")
    last = layers[layers.layer == num_layers]
    bad = last[last.top_token_id != last.final_top_token_id]
    fails += [f"{r.question_id}/{r.sample_idx} token {r.answer_token_index}: last layer top differs from final_top_token_id"
              for r in bad.itertuples(index=False)]
    if not np.allclose(last.p_top.to_numpy(), last.p_final_token.to_numpy(), atol=1e-6):
        fails.append("last layer p_top differs from p_final_token")
    return _result("tokens", len(last), fails)


def check_first_content(answers: pd.DataFrame, tokenizer=None) -> dict:
    """The first content token is inside the span, and (with a tokenizer) holds the first answer word's first letter."""
    fails = []
    ok = answers[answers.trace_status == "ok"]
    for r in ok.itertuples(index=False):
        k = r.first_content_token_idx
        if pd.isna(k) or not (r.answer_token_start <= k < r.answer_token_end):
            fails.append(f"{r.question_id}/{r.sample_idx}: first content token {k} outside [{r.answer_token_start}, {r.answer_token_end})")
            continue
        if tokenizer is not None:
            # Characters this token completes in the decoded output (a multibyte letter can span tokens)
            from ddk.cache import token_char_offsets

            ids = [int(t) for t in r.gen_token_ids]
            a, b = token_char_offsets(tokenizer, ids)[int(k)]
            piece = tokenizer.decode(ids, skip_special_tokens=True)[a:b]
            words = [w for w in r.raw_output[r.answer_char_start:r.answer_char_end].split() if normalize(w)]
            first = next((c for c in words[0] if c.isalnum()), None) if words else None
            if first is None or first not in piece:
                fails.append(f"{r.question_id}/{r.sample_idx}: token {k} is {piece!r}, first answer word {words[:1]}")
    others = answers[answers.trace_status != "ok"]
    fails += [f"{r.question_id}/{r.sample_idx}: {r.trace_status} but has a first content token"
              for r in others.itertuples(index=False) if not pd.isna(r.first_content_token_idx)]
    return _result("first", len(answers), fails)


def check_spans(answers: pd.DataFrame, tokenizer) -> dict:
    """Recompute span columns from the stored tokens and character span."""
    from ddk.cache import answer_span

    fails = []
    for row in answers.to_dict("records"):
        span = answer_span(tokenizer, row)
        for f in SPAN_FIELDS:
            if not _same(getattr(span, f), row[f]):
                fails.append(f"{row['question_id']}/{row['sample_idx']} {f}: stored {row[f]!r}, recomputed {getattr(span, f)!r}")
                break
    return _result("spans", len(answers), fails)


def check_run(run_dir: str | Path, tokenizer=None, seed: int = 0) -> dict:
    run = Path(run_dir)
    man = json.loads((run / "manifest.json").read_text())
    answers = pd.read_parquet(run / "answers.parquet")
    layers = pd.read_parquet(run / "token_layers.parquet")
    results = [check_schema(answers, layers)]
    if results[0]["passed"]:
        L = int(man.get("num_layers") or layers["layer"].max())
        results += [
            check_manifest(man, answers, layers),
            check_regrade(answers),
            check_layers(answers, layers, L),
            check_trace(layers, seed),
            check_tokens(answers, layers, L),
            check_first_content(answers, tokenizer),
        ]
        if tokenizer is not None:
            results.append(check_spans(answers, tokenizer))
    return {
        "run_id": man.get("run_id"),
        "lens": man.get("lens"),
        "answers": len(answers),
        "token_layers": len(layers),
        "tokenizer_checks": tokenizer is not None,
        "passed": all(r["passed"] for r in results),
        "checks": results,
    }


def check_pair(logit_dir: str | Path, tuned_dir: str | Path) -> dict:
    """A tuned-lens run and its logit-lens run share generation: answers equal, last layer equal.

    Below the last layer only the residual-stream columns may differ, and the attn and mlp
    entropies (always logit lens) must match.
    """
    a = pd.read_parquet(Path(logit_dir) / "answers.parquet").drop(columns="run_id")
    b = pd.read_parquet(Path(tuned_dir) / "answers.parquet").drop(columns="run_id")
    fails = []
    try:
        pd.testing.assert_frame_equal(a, b)
    except AssertionError as e:
        fails.append(f"answers differ: {str(e).splitlines()[0]}")
    la = pd.read_parquet(Path(logit_dir) / "token_layers.parquet").sort_values(LAYER_KEY[1:]).reset_index(drop=True)
    lb = pd.read_parquet(Path(tuned_dir) / "token_layers.parquet").sort_values(LAYER_KEY[1:]).reset_index(drop=True)
    if len(la) != len(lb) or not la[LAYER_KEY[1:]].equals(lb[LAYER_KEY[1:]]):
        fails.append("token_layers keys differ")
    else:
        for col in ["gen_token_id", "final_top_token_id", "entropy_attn", "entropy_mlp"]:
            if not np.allclose(la[col].to_numpy(), lb[col].to_numpy(), atol=1e-6):
                fails.append(f"{col} differs")
        last = la.layer == la.layer.max()
        for col in TRACE_VALUES:
            if not np.allclose(la.loc[last, col].to_numpy(), lb.loc[last, col].to_numpy(), atol=1e-6):
                fails.append(f"last layer {col} differs")
    return _result("pair", len(a), fails)
