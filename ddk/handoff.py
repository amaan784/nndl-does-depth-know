"""Check that a finished run can be used from its files alone, as the detector will use it.

The file checks read only answers.parquet, token_layers.parquet and manifest.json (plus the
tokenizer for span checks). Nothing is regenerated.

  schema      documented columns present, key columns unique, Int64 first content index
  manifest    provenance fields present and non-null, versions match this code
  coverage    questions match the split in the splits file (same order), num_samples per question
  regrade     every answer re-graded from raw_output and aliases reproduces the stored grade,
              and the stored character span holds the extracted answer
  layers      rows exist for exactly the span tokens, each with layers 1..L once
  values      every value finite, probabilities in [0, 1], entropies in [0, log V]
  trace       reader contract: trajectories rebuilt from shuffled rows by key equal the ordered ones
  tokens      gen_token_id matches gen_token_ids, last layer top equals final_top_token_id
  first       first content token lies in the span and holds the first answer word's first character
  spans       (tokenizer) span columns recomputed from the stored tokens match

The file checks cannot see a value written under the wrong layer or token, since any such
mislabelling is self-consistent. check_recompute closes that gap: it re-runs the cache
forward pass for a sample of answers and compares every stored value.

Each check returns passed, number checked, number failed and up to five examples.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.config import CACHE_SCHEMA_VERSION
from ddk.grading import GRADER_VERSION, grade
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
TOKEN_KEY = ["question_id", "sample_idx", "answer_token_index"]
PROBS = ["p_top", "p_final_token", "p_gen_token"]
ENTROPIES = ["entropy_resid", "entropy_attn", "entropy_mlp"]
TRACE_VALUES = ["top_token_id", *PROBS, *ENTROPIES]
MANIFEST_FIELDS = [
    "run_id", "split", "n_questions", "seed", "decoding", "model_name", "model_revision", "tokenizer_revision",
    "precision", "num_layers", "dataset_revision", "splits_file_sha256", "cache_schema_version",
    "grader_version", "prompt_version", "git_commit", "lens", "batch_size", "generation_settings",
]
GRADE_FIELDS = ["extracted_answer", "normalized_answer", "matched_alias", "match_type", "correct_strict", "correct_lenient"]
SPAN_FIELDS = ["answer_token_start", "answer_token_end", "first_content_token_idx", "trace_status"]
PROB_TOL = 1e-4
ENTROPY_TOL = 1e-2


def _result(name: str, checked: int, failures: list) -> dict:
    return {"check": name, "passed": not failures, "checked": int(checked), "failures": len(failures),
            "examples": [str(f) for f in failures[:5]]}


def _missing(x) -> bool:
    return x is None or x is pd.NA or (isinstance(x, float) and math.isnan(x))


def _same(a, b) -> bool:
    return _missing(b) if _missing(a) else (not _missing(b) and a == b)


def _key(r) -> str:
    return f"{r.question_id}/{int(r.sample_idx)}"


# --- file checks -------------------------------------------------------------------

def check_schema(answers: pd.DataFrame, layers: pd.DataFrame) -> dict:
    fails = [f"answers missing {c}" for c in ANSWER_COLUMNS if c not in answers]
    fails += [f"token_layers missing {c}" for c in LAYER_COLUMNS if c not in layers]
    if answers.empty:
        fails.append("answers.parquet has no rows")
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
    fails = [f"{k} missing or null" for k in MANIFEST_FIELDS if _missing(man.get(k))]
    expected = {"grader_version": GRADER_VERSION, "prompt_version": PROMPT_VERSION,
                "cache_schema_version": CACHE_SCHEMA_VERSION}
    fails += [f"{k} is {man[k]}, this code is {v}" for k, v in expected.items() if not _missing(man.get(k)) and man[k] != v]
    for col, field in [("run_id", "run_id"), ("model_revision", "model_revision"), ("model_name", "model_name"),
                       ("precision", "precision"), ("split", "split")]:
        vals = set(answers[col].tolist())
        if vals != {man.get(field)}:
            fails.append(f"answers {col} {sorted(map(str, vals))[:3]} differs from manifest {man.get(field)!r}")
    from ddk.models import quantization_settings

    if man.get("precision") and man.get("quantization") != quantization_settings(man["precision"]):
        fails.append(f"quantization {man.get('quantization')} does not match precision {man['precision']!r}")
    trained = (man.get("lens_meta") or {}).get("model_precision")
    if "lens_precision_matches_run" in man and man["lens_precision_matches_run"] != (trained is None or trained == man.get("precision")):
        fails.append("lens_precision_matches_run disagrees with lens_meta and precision")
    if len(layers) and set(layers["lens"]) != {man.get("lens")}:
        fails.append(f"token_layers lens {sorted(set(layers['lens']))} differs from manifest {man.get('lens')!r}")
    return _result("manifest", len(MANIFEST_FIELDS), fails)


def check_coverage(man: dict, answers: pd.DataFrame, splits_file: str | Path | None = "data/splits.csv") -> dict:
    """Question IDs and their order match the split (a prefix for --limit runs), num_samples each."""
    fails = []
    qids = answers.drop_duplicates("question_id")["question_id"].tolist()
    if man.get("n_questions") != len(qids):
        fails.append(f"{len(qids)} questions in answers, manifest n_questions {man.get('n_questions')}")
    k = (man.get("decoding") or {}).get("num_samples")
    want = list(range(k)) if k else None
    for qid, s in answers.groupby("question_id", sort=False)["sample_idx"]:
        if sorted(int(x) for x in s) != want:
            fails.append(f"{qid} has sample_idx {sorted(s.tolist())}, expected 0..{(k or 0) - 1}")
    if splits_file is not None and Path(splits_file).exists():
        from ddk.data.questions import question_file, question_ids
        from ddk.run import sha256_file

        # a Natural Questions run is checked against its own question list
        splits_file = question_file(man.get("dataset"), splits_file)
        if sha256_file(splits_file) != man.get("splits_file_sha256"):
            fails.append(f"{splits_file} differs from the splits file the run used (sha256)")
        else:
            split_ids = question_ids(man.get("dataset"), splits_file, man["split"])
            if qids != split_ids[: len(qids)]:
                bad = next(i for i, (a, b) in enumerate(zip(qids, split_ids + [None] * len(qids))) if a != b)
                fails.append(f"question {bad} is {qids[bad]}, split {man['split']!r} has {split_ids[bad] if bad < len(split_ids) else 'nothing'}")
    return _result("coverage", len(answers), fails)


def check_regrade(answers: pd.DataFrame) -> dict:
    fails = []
    for row in answers.itertuples(index=False):
        g = grade(row.raw_output, list(row.aliases))
        bad = next((f for f in GRADE_FIELDS if not _same(getattr(g, f), getattr(row, f))), None)
        if bad:
            fails.append(f"{_key(row)} {bad}: stored {getattr(row, bad)!r}, regraded {getattr(g, bad)!r}")
        elif row.raw_output[row.answer_char_start:row.answer_char_end] != row.extracted_answer:
            fails.append(f"{_key(row)}: characters {row.answer_char_start}..{row.answer_char_end} are not the extracted answer")
    return _result("regrade", len(answers), fails)


def check_layers(answers: pd.DataFrame, layers: pd.DataFrame, num_layers: int) -> dict:
    """Rows exist for exactly the span tokens of each answer, each with layers 1..L once."""
    fails = []
    expected = {(r.question_id, int(r.sample_idx), j) for r in answers.itertuples(index=False)
                for j in range(int(r.answer_token_start), int(r.answer_token_end))}
    full = list(range(1, num_layers + 1))
    got = set()
    for key, ls in layers.groupby(TOKEN_KEY)["layer"]:
        key = (key[0], int(key[1]), int(key[2]))
        got.add(key)
        if sorted(ls.tolist()) != full:
            fails.append(f"{key} has layers {sorted(ls.tolist())[:5]}..., expected 1..{num_layers}")
    fails += [f"{k} has no token_layers rows" for k in sorted(expected - got)]
    fails += [f"{k} has rows but is outside the answer span" for k in sorted(got - expected)]
    return _result("layers", len(expected), fails)


def check_values(layers: pd.DataFrame, vocab_size: int | None = None) -> dict:
    fails = []
    for col in PROBS + ENTROPIES:
        v = layers[col].to_numpy(dtype=float)
        if not np.isfinite(v).all():
            fails.append(f"{col}: {int((~np.isfinite(v)).sum())} non-finite values")
            continue
        hi = 1 + PROB_TOL if col in PROBS else (math.log(vocab_size) + ENTROPY_TOL if vocab_size else math.inf)
        lo = -PROB_TOL if col in PROBS else -ENTROPY_TOL
        out = (v < lo) | (v > hi)
        if out.any():
            fails.append(f"{col}: {int(out.sum())} values outside [{lo:g}, {hi:g}], e.g. {v[out][0]:g}")
    # p_top is the largest probability at a layer
    over = (layers.p_final_token > layers.p_top + PROB_TOL) | (layers.p_gen_token > layers.p_top + PROB_TOL)
    if over.any():
        fails.append(f"{int(over.sum())} rows give a token more probability than p_top")
    return _result("values", len(layers), fails)


def trajectory(layers: pd.DataFrame, question_id: str, sample_idx: int, token_idx: int) -> pd.DataFrame:
    """One token's per-layer values, ordered by layer, from rows in any order."""
    t = layers[(layers.question_id == question_id) & (layers.sample_idx == sample_idx)
               & (layers.answer_token_index == token_idx)]
    return t.sort_values("layer").reset_index(drop=True)


def check_trace(layers: pd.DataFrame, seed: int = 0) -> dict:
    """Reader contract: sorting shuffled rows by key rebuilds the ordered trajectories.

    With unique keys (checked in schema) this holds by construction. It documents how the
    detector must read the file. It cannot see mislabelled layers. check_recompute can.
    """
    if layers.empty:
        return _result("trace", 0, [])
    ordered = layers.sort_values(LAYER_KEY).reset_index(drop=True)
    rebuilt = layers.sample(frac=1.0, random_state=seed).sort_values(LAYER_KEY).reset_index(drop=True)
    fails = [f"{c} differs after shuffling" for c in TRACE_VALUES
             if not np.array_equal(ordered[c].to_numpy(), rebuilt[c].to_numpy(), equal_nan=ordered[c].dtype.kind == "f")]
    return _result("trace", ordered.groupby(TOKEN_KEY).ngroups, fails)


def check_tokens(answers: pd.DataFrame, layers: pd.DataFrame, num_layers: int) -> dict:
    fails = []
    gen = {(r.question_id, int(r.sample_idx)): [int(t) for t in r.gen_token_ids] for r in answers.itertuples(index=False)}
    for r in layers[[*TOKEN_KEY, "gen_token_id"]].drop_duplicates().itertuples(index=False):
        ids = gen.get((r.question_id, int(r.sample_idx)))
        if ids is None or not (0 <= r.answer_token_index < len(ids)) or ids[r.answer_token_index] != r.gen_token_id:
            fails.append(f"{_key(r)} token {r.answer_token_index}: gen_token_id {r.gen_token_id} not in gen_token_ids")
    if layers.groupby(TOKEN_KEY)["final_top_token_id"].nunique().gt(1).any():
        fails.append("final_top_token_id changes across layers of one token")
    last = layers[layers.layer == num_layers]
    bad = last[last.top_token_id != last.final_top_token_id]
    fails += [f"{_key(r)} token {r.answer_token_index}: last layer top differs from final_top_token_id"
              for r in bad.itertuples(index=False)]
    if not np.allclose(last.p_top.to_numpy(), last.p_final_token.to_numpy(), atol=1e-6):
        fails.append("last layer p_top differs from p_final_token")
    return _result("tokens", len(last), fails)


def check_first_content(answers: pd.DataFrame, tokenizer=None) -> dict:
    """First content token is inside the span, and (with a tokenizer) holds the character the
    cache defines as the start of the answer (ddk.cache.first_content_char)."""
    from ddk.cache import first_content_char, token_char_offsets

    fails = []
    for r in answers[answers.trace_status == "ok"].itertuples(index=False):
        k = r.first_content_token_idx
        if _missing(k) or not (r.answer_token_start <= k < r.answer_token_end):
            fails.append(f"{_key(r)}: first content token {k} outside [{r.answer_token_start}, {r.answer_token_end})")
            continue
        if tokenizer is not None:
            ids = [int(t) for t in r.gen_token_ids]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            a, b = token_char_offsets(tokenizer, ids)[int(k)]
            c = first_content_char(text, int(r.answer_char_start), int(r.answer_char_end))
            if c is None or not (a <= c < b):
                fails.append(f"{_key(r)}: token {k} covers {text[a:b]!r}, answer starts at {text[c:c + 1] if c is not None else None!r}")
    fails += [f"{_key(r)}: {r.trace_status} but has a first content token"
              for r in answers[answers.trace_status != "ok"].itertuples(index=False) if not _missing(r.first_content_token_idx)]
    fails += [f"{_key(r)}: empty_answer but span is not empty"
              for r in answers[answers.trace_status == "empty_answer"].itertuples(index=False)
              if r.answer_token_end > r.answer_token_start]
    return _result("first", len(answers), fails)


def check_spans(answers: pd.DataFrame, tokenizer) -> dict:
    """Recompute span columns from the stored tokens and character span.

    This re-runs the code that wrote them, so it catches damaged files or a changed
    tokenizer, not a bug in that code.
    """
    from ddk.cache import answer_span

    fails = []
    for row in answers.to_dict("records"):
        span = answer_span(tokenizer, row)
        bad = next((f for f in SPAN_FIELDS if not _same(getattr(span, f), row[f])), None)
        if bad:
            fails.append(f"{row['question_id']}/{row['sample_idx']} {bad}: stored {row[bad]!r}, recomputed {getattr(span, bad)!r}")
    return _result("spans", len(answers), fails)


# --- model-backed check ---------------------------------------------------------------

RECOMPUTE_ATOL = {"p_top": 0.02, "p_final_token": 0.02, "p_gen_token": 0.02,
                  "entropy_resid": 0.05, "entropy_attn": 0.05, "entropy_mlp": 0.05}
RECOMPUTE_MIN_TOP_AGREEMENT = 0.95


def check_recompute(answers: pd.DataFrame, layers: pd.DataFrame, lm, lens, n: int = 5, seed: int = 0) -> dict:
    """Re-run the cache forward pass for n sampled answers and compare every stored value.

    Catches values stored under the wrong layer or token, which no file check can see.
    Tolerances allow a different device than the run used (fp16 differences). Top tokens may
    differ only at near-ties.
    """
    from ddk.cache import AnswerSpan, cache_answer

    ok = answers[answers.trace_status == "ok"]
    sample = ok.sample(n=min(n, len(ok)), random_state=seed)
    fails, agree, total = [], 0, 0
    for row in sample.to_dict("records"):
        span = AnswerSpan(int(row["answer_token_start"]), int(row["answer_token_end"]),
                          int(row["first_content_token_idx"]), row["mean_answer_logprob"], row["trace_status"])
        fresh = pd.DataFrame(cache_answer(lm, lens, row, span).rows).sort_values(TOKEN_KEY[2:] + ["layer"]).reset_index(drop=True)
        stored = layers[(layers.question_id == row["question_id"]) & (layers.sample_idx == row["sample_idx"])]
        stored = stored.sort_values(["answer_token_index", "layer"]).reset_index(drop=True)
        name = f"{row['question_id']}/{row['sample_idx']}"
        if len(fresh) != len(stored) or not (fresh[["answer_token_index", "layer"]].to_numpy() == stored[["answer_token_index", "layer"]].to_numpy()).all():
            fails.append(f"{name}: recomputed rows do not match the stored keys")
            continue
        for col, tol in RECOMPUTE_ATOL.items():
            diff = np.abs(fresh[col].to_numpy(dtype=float) - stored[col].to_numpy(dtype=float))
            if not (diff <= tol).all():
                i = int(np.argmax(diff))
                fails.append(f"{name} {col}: max diff {diff[i]:.3g} at token {stored.answer_token_index[i]} layer {stored.layer[i]}")
        agree += int((fresh.top_token_id.to_numpy() == stored.top_token_id.to_numpy()).sum())
        total += len(fresh)
    if total and agree / total < RECOMPUTE_MIN_TOP_AGREEMENT:
        fails.append(f"top token agrees on {agree}/{total} rows")
    return _result("recompute", len(sample), fails)


# --- run and pair -------------------------------------------------------------------------

def check_run(run_dir: str | Path, tokenizer=None, seed: int = 0, splits_file: str | Path | None = "data/splits.csv",
              lm=None, lens=None, recompute: int = 0) -> dict:
    run = Path(run_dir)
    man = json.loads((run / "manifest.json").read_text())
    answers = pd.read_parquet(run / "answers.parquet")
    layers = pd.read_parquet(run / "token_layers.parquet")
    results = [check_schema(answers, layers)]
    if results[0]["passed"]:
        L = int(man.get("num_layers") or layers["layer"].max())
        results += [
            check_manifest(man, answers, layers),
            check_coverage(man, answers, splits_file),
            check_regrade(answers),
            check_layers(answers, layers, L),
            check_values(layers, len(tokenizer) if tokenizer is not None else None),
            check_trace(layers, seed),
            check_tokens(answers, layers, L),
            check_first_content(answers, tokenizer),
        ]
        if tokenizer is not None:
            results.append(check_spans(answers, tokenizer))
        if lm is not None and recompute > 0:
            results.append(check_recompute(answers, layers, lm, lens, recompute, seed))
    return {
        "run_id": man.get("run_id"),
        "lens": man.get("lens"),
        "answers": len(answers),
        "token_layers": len(layers),
        "tokenizer_checks": tokenizer is not None,
        "recomputed": recompute if lm is not None else 0,
        "passed": all(r["passed"] for r in results),
        "checks": results,
    }


def _environment(man: dict) -> dict:
    sessions = man.get("sessions") or [{"device": man.get("device"), "platform": man.get("platform")}]
    return {"batch_size": man.get("batch_size"), "precision": man.get("precision"), "seed": man.get("seed"),
            "decoding": man.get("decoding"),
            "devices": sorted({str(s.get("device")) for s in sessions}),
            "platforms": sorted({str(s.get("platform")) for s in sessions})}


def check_pair(logit_dir: str | Path, tuned_dir: str | Path) -> dict:
    """A tuned-lens run and its logit-lens run share generation: answers equal, last layer equal.

    That holds only on the same device type, batch size, precision and decoding, so those are
    compared first and reported. Below the last layer only the residual-stream columns may
    differ, and the attn and mlp entropies (always logit lens) must match.
    """
    logit_dir, tuned_dir = Path(logit_dir), Path(tuned_dir)
    fails = []
    env = [_environment(json.loads((d / "manifest.json").read_text())) for d in (logit_dir, tuned_dir)]
    fails += [f"{k} differs: logit {env[0][k]!r}, tuned {env[1][k]!r}" for k in env[0] if env[0][k] != env[1][k]]
    a = pd.read_parquet(logit_dir / "answers.parquet").drop(columns="run_id")
    b = pd.read_parquet(tuned_dir / "answers.parquet").drop(columns="run_id")
    if len(a) != len(b) or not a[["question_id", "sample_idx"]].equals(b[["question_id", "sample_idx"]]):
        fails.append("answer rows differ in number or order")
    else:
        diff = [c for c in a.columns if c in b and not a[c].astype(str).equals(b[c].astype(str))]
        if diff:
            col = diff[0]
            i = int(np.flatnonzero(a[col].astype(str).to_numpy() != b[col].astype(str).to_numpy())[0])
            fails.append(f"answers differ in {diff}, first at {a.question_id[i]}: {a[col][i]!r} vs {b[col][i]!r}")
    la = pd.read_parquet(logit_dir / "token_layers.parquet").sort_values(LAYER_KEY[1:]).reset_index(drop=True)
    lb = pd.read_parquet(tuned_dir / "token_layers.parquet").sort_values(LAYER_KEY[1:]).reset_index(drop=True)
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
