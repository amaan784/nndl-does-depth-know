"""Failure audit: 100 exact-match failures from dev data, each read and labeled.

Labels:
  clear_error  the answer is wrong
  paraphrase   the answer is right but does not exactly match an alias
  ambiguous    the question or aliases allow more than one reading, or the answer cannot be judged

Sampling: 25 strict failures per (model, split) from the fp16 greedy logit-lens fit and val
runs, seed 20261205. Test data is never read. Every strict failure is eligible, including empty
answers, so the labels estimate the share of strict failures that are actually right. Strata
are equal in size, not proportional, so pooled shares are reweighted by each stratum's failure
count (stored with the sample).

sample writes the CSV and data/audit_sample.json (source runs, stratum sizes, a hash of the
sampled rows). summarize checks the CSV still holds exactly those rows.

summarize re-grades every row with the current grader and reports the lenient rule against the
labels. The sample holds only the few failures the lenient rule credits, so its precision comes
with the count and a Wilson interval. Ambiguous rows count against precision, a lower bound.

Freeze: the summary stores the regraded (extracted answer, strict, lenient, match type) of every
audit row. A test regrades and compares, so any change in grading behavior on these answers,
in ddk/grading.py or in the stop rule it uses, fails until a new audit is done. Edits that
do not change behavior pass.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from ddk.grading import GRADER_VERSION, grade

LABELS = ("clear_error", "paraphrase", "ambiguous")
AUDIT_SPLITS = ("fit", "val")
PER_STRATUM = 25
AUDIT_SEED = 20261205
COLUMNS = ["audit_id", "model", "split", "question_id", "run_id", "question", "aliases_json", "raw_output",
           "extracted_answer", "correct_lenient", "match_type", "same_question_other_model", "label", "reason"]


def short_model(name: str) -> str:
    return name.split("/")[-1].lower().replace("-instruct", "")


def audit_runs(root: str | Path) -> list[Path]:
    """Run directories eligible for the audit: fp16, greedy, logit lens, full fit or val."""
    out = []
    for man_path in sorted(Path(root).glob("*/manifest.json")):
        man = json.loads(man_path.read_text())
        if (man.get("split") in AUDIT_SPLITS and man.get("precision") == "fp16" and man.get("lens") in ("logit", None)
                and not (man.get("decoding") or {}).get("do_sample") and "_first" not in man.get("run_id", "")):
            out.append(man_path.parent)
    return out


def check_grader_versions(manifests: list[dict]) -> None:
    stale = [m.get("run_id") for m in manifests if m.get("grader_version") != GRADER_VERSION]
    if stale:
        raise ValueError(f"runs graded with another grader version than {GRADER_VERSION}: {stale}")


def sample_hash(df: pd.DataFrame) -> str:
    keys = df.sort_values("audit_id")[["audit_id", "model", "split", "question_id"]].astype(str)
    return hashlib.sha256("\n".join("\t".join(r) for r in keys.itertuples(index=False)).encode()).hexdigest()


def sample_failures(answers: list[pd.DataFrame], per_stratum: int = PER_STRATUM,
                    seed: int = AUDIT_SEED) -> tuple[pd.DataFrame, dict]:
    """Sample strict failures, `per_stratum` from each (model, split). Returns (rows, metadata)."""
    df = pd.concat(answers, ignore_index=True)
    if not df["split"].isin(AUDIT_SPLITS).all():
        raise ValueError(f"audit reads only {AUDIT_SPLITS}, got {sorted(set(df['split']) - set(AUDIT_SPLITS))}")
    if df.duplicated(["model_name", "split", "question_id", "sample_idx"]).any():
        raise ValueError("the same run appears twice")
    df["model"] = df["model_name"].map(short_model)
    fails = df[df["correct_strict"] == 0]
    parts, strata = [], {}
    for (model, split), g in fails.groupby(["model", "split"], sort=True):
        if len(g) < per_stratum:
            raise ValueError(f"{model} {split} has {len(g)} failures, need {per_stratum}")
        parts.append(g.sort_values("question_id").sample(n=per_stratum, random_state=seed))
        strata[f"{model}/{split}"] = {"answers": int(((df.model == model) & (df.split == split)).sum()),
                                      "strict_failures": len(g),
                                      "lenient_only": int((g["correct_lenient"] == 1).sum())}
    out = pd.concat(parts, ignore_index=True)
    out["aliases_json"] = out["aliases"].map(lambda a: json.dumps([str(x) for x in a], ensure_ascii=False))
    counts = out.groupby(["split", "question_id"])["model"].transform("nunique")
    out["same_question_other_model"] = counts > 1
    out["label"], out["reason"] = "", ""
    out["audit_id"] = [f"a{i:03d}" for i in range(len(out))]
    out = out[COLUMNS]
    meta = {"seed": seed, "per_stratum": per_stratum, "grader_version": GRADER_VERSION,
            "runs": sorted(set(out["run_id"])), "strata": strata, "sample_sha256": sample_hash(out)}
    return out, meta


def _norm_label(x) -> str:
    return str(x).strip().lower().replace(" ", "_")


def validate(df: pd.DataFrame, meta: dict | None = None) -> list[str]:
    problems = [f"missing column {c}" for c in COLUMNS if c not in df]
    if problems:
        return problems
    expected = (meta or {}).get("per_stratum", PER_STRATUM) * 4
    if len(df) != expected:
        problems.append(f"{len(df)} rows, expected {expected}")
    if df["audit_id"].duplicated().any():
        problems.append("duplicate audit_id")
    if df.duplicated(["model", "split", "question_id"]).any():
        problems.append("duplicate (model, split, question_id)")
    if not df["split"].isin(AUDIT_SPLITS).all():
        problems.append("rows outside fit and val")
    if meta is not None and sample_hash(df) != meta.get("sample_sha256"):
        problems.append("rows differ from the seeded sample in audit_sample.json")
    problems += [f"{a}: label {l!r} not in {LABELS}" for a, l in zip(df["audit_id"], df["label"]) if _norm_label(l) not in LABELS]
    if "first_pass_label" in df:
        for audit_id, label in zip(df["audit_id"], df["first_pass_label"]):
            if _norm_label(label) not in LABELS:
                problems.append(f"{audit_id}: first_pass_label {label!r} not in {LABELS}")
    problems += [f"{a}: no reason" for a, r in zip(df["audit_id"], df["reason"].fillna("").astype(str)) if not r.strip()]
    for a, j in zip(df["audit_id"], df["aliases_json"]):
        try:
            if not isinstance(json.loads(j), list):
                raise ValueError
        except (ValueError, TypeError):
            problems.append(f"{a}: aliases_json is not a JSON list")
    return problems


def regrade(df: pd.DataFrame) -> pd.DataFrame:
    """Grade every row again with the current grader."""
    rows = []
    for r in df.itertuples(index=False):
        g = grade(str(r.raw_output), json.loads(r.aliases_json))
        rows.append({"audit_id": r.audit_id, "extracted_answer": g.extracted_answer, "correct_strict": int(g.correct_strict),
                     "correct_lenient": int(g.correct_lenient), "match_type": g.match_type or ""})
    return pd.DataFrame(rows)


def behavior_sha256(graded: pd.DataFrame) -> str:
    """Hash of what the grader does on the audit rows.

    Lines end in \\n on every platform. pandas otherwise ends them with os.linesep, so the same
    grades would hash differently on Windows.
    """
    cols = ["audit_id", "extracted_answer", "correct_strict", "correct_lenient", "match_type"]
    text = graded.sort_values("audit_id")[cols].astype(str).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _rate(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "wilson95": wilson(int(k), int(n))}


def summarize(df: pd.DataFrame, meta: dict) -> dict:
    problems = validate(df, meta)
    if problems:
        raise ValueError(f"audit is not complete: {problems[:5]}")
    df = df.assign(label=df["label"].map(_norm_label))
    graded = regrade(df)
    if (graded["correct_strict"] != 0).any():
        raise ValueError(f"rows the current grader marks strict-correct: {graded.audit_id[graded.correct_strict != 0].tolist()[:5]}")
    stored = df["correct_lenient"].astype(str).str.strip()
    changed = graded.audit_id[stored.values != graded["correct_lenient"].astype(str).values].tolist()
    lenient = graded["correct_lenient"].values == 1
    para = (df["label"] == "paraphrase").values

    per_model = {}
    for model, g in df.groupby("model"):
        idx = (df["model"] == model).values
        weights = {k.split("/")[1]: v["strict_failures"] for k, v in meta["strata"].items() if k.startswith(model + "/")}
        right = {s: float((g[g.split == s].label == "paraphrase").mean()) for s in weights}
        per_model[model] = {
            "labels": {k: int((g.label == k).sum()) for k in LABELS},
            "paraphrase_share": _rate((g.label == "paraphrase").sum(), len(g)),
            "paraphrase_share_weighted": round(sum(right[s] * w for s, w in weights.items()) / sum(weights.values()), 4),
            "lenient_recall": _rate((lenient & para & idx).sum(), (para & idx).sum()),
        }
    return {
        "n": len(df),
        "labels": {k: int((df.label == k).sum()) for k in LABELS},
        "per_model": per_model,
        "lenient_recall": _rate((lenient & para).sum(), para.sum()),
        "lenient_precision": _rate((lenient & para).sum(), lenient.sum()),
        "lenient_credited_by_label": {k: int((lenient & (df.label == k).values).sum()) for k in LABELS},
        "lenient_regrade_changed": changed,
        "same_question_both_models": int(df["same_question_other_model"].astype(str).str.lower().eq("true").sum()),
        "strata": meta["strata"],
        "runs": meta["runs"],
        "sample_sha256": meta["sample_sha256"],
        "grader_version": GRADER_VERSION,
        "grader_behavior_sha256": behavior_sha256(graded),
        "seed": meta["seed"],
        "notes": "Shares are over strict failures. Weighted shares reweight the equal-size strata by their failure counts. "
                 "Lenient precision has few credited rows, see k and n, and ambiguous rows count against it.",
    }
