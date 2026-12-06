"""build features.parquet and features_meta.json for one cached run directory"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.baselines import add_logprob_feature
from ddk.config import CACHE_SCHEMA_VERSION
from ddk.features import VARIANTS, build_feature_table, status_counts
from ddk.run import git_state, sha256_file

# 2: for a tuned run, ent_resid_* comes from the paired logit-lens run
FEATURE_SCHEMA_VERSION = 2
SPLITS_CSV = Path(__file__).resolve().parents[1] / "data" / "splits.csv"
SOURCE_FIELDS = (
    "run_id", "model_name", "model_revision", "tokenizer_revision", "precision", "split",
    "seed", "lens", "cache_schema_version", "num_layers", "dataset_revision", "splits_file_sha256",
)
# plan item 6: trajectories may use the tuned lens, entropies always use the logit lens
ENTROPY_LENS = "logit"
PAIRED_RUN_FIELDS = ("model_name", "model_revision", "precision", "split", "seed", "num_layers")
PAIRED_ANSWER_COLUMNS = ("gen_token_ids", "answer_token_start", "answer_token_end", "correct_strict")
LAYER_KEY = ["question_id", "sample_idx", "answer_token_index", "layer"]


def check_run_labels(run: Path, manifest: dict, answers: pd.DataFrame, token_layers: pd.DataFrame) -> None:
    """rows must carry the run id and lens their manifest names"""
    expected = {"run_id": manifest.get("run_id"), "lens": manifest.get("lens")}
    for name, frame in (("answers", answers), ("token_layers", token_layers)):
        for column, value in expected.items():
            if column not in frame.columns:
                continue
            found = sorted(set(frame[column].tolist()))
            if found != [value]:
                raise ValueError(f"{run} {name} has {column} {found}, the manifest says {value!r}")


def run_source(manifest: dict) -> tuple[dict, list]:
    """the manifest fields that identify a run, and the ones it left empty"""
    source = {}
    missing = []
    for name in SOURCE_FIELDS:
        source[name] = manifest.get(name)
        if source[name] is None:
            missing.append(name)
    # the lens name alone does not say which tuned-lens checkpoint was used
    lens_meta = manifest.get("lens_meta") or {}
    source["lens_sha256"] = lens_meta.get("translators_sha256")
    return source, missing


def resolve_pilot_splits(table: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """pilot rows are labelled 'pilot', so look up each question's fit or val split"""
    pilot = splits[splits["pilot"].astype(int) == 1].set_index("question_id")["split"]
    resolved = table["question_id"].map(pilot)
    if resolved.isna().any():
        missing = sorted(set(table.loc[resolved.isna(), "question_id"].tolist()))
        raise ValueError(f"questions not flagged as pilot in splits.csv: {missing[:5]}")
    result = table.copy()
    result["split"] = resolved
    return result


def read_manifest(run: Path) -> dict:
    """a cached run's manifest, refusing runs without a cache or with another schema"""
    manifest = json.loads((run / "manifest.json").read_text())
    if "lens" not in manifest:
        raise ValueError(f"{run} has no cache yet, run scripts/cache.py first")
    if manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"{run} uses cache schema {manifest.get('cache_schema_version')}, "
            f"features expect {CACHE_SCHEMA_VERSION}"
        )
    return manifest


def answer_signatures(answers: pd.DataFrame) -> dict:
    """(question, sample) -> generated tokens, span and grade, to compare two runs"""
    signatures = {}
    for row in answers.to_dict("records"):
        key = (row["question_id"], int(row["sample_idx"]))
        values = []
        for column in PAIRED_ANSWER_COLUMNS:
            if column == "gen_token_ids":
                values.append(tuple(np.asarray(row[column], dtype=int).tolist()))
            elif pd.isna(row[column]):
                values.append(None)
            else:
                values.append(int(row[column]))
        signatures[key] = tuple(values)
    return signatures


def check_paired_runs(manifest: dict, answers: pd.DataFrame, entropy_manifest: dict,
                      entropy_answers: pd.DataFrame) -> None:
    """the tuned and logit runs must hold the same model, questions and generated answers"""
    if entropy_manifest["lens"] != ENTROPY_LENS:
        raise ValueError(f"the entropy run uses the {entropy_manifest['lens']} lens, expected {ENTROPY_LENS}")
    if manifest["lens"] == ENTROPY_LENS:
        raise ValueError("the run already reads the logit lens, so it needs no separate entropy run")
    for field in PAIRED_RUN_FIELDS:
        if manifest.get(field) != entropy_manifest.get(field):
            raise ValueError(f"the two runs differ in {field}: {manifest.get(field)!r} "
                             f"and {entropy_manifest.get(field)!r}")
    ours = answer_signatures(answers)
    theirs = answer_signatures(entropy_answers)
    if set(ours) != set(theirs):
        raise ValueError("the two runs hold different (question, sample) pairs")
    differing = []
    for key, signature in ours.items():
        if theirs[key] != signature:
            differing.append(key)
    if differing:
        # same device and batch size give identical answers, so a difference means a mismatch
        raise ValueError(f"answers differ between the two runs for {len(differing)} pairs, "
                         f"first {differing[0]}")


def swap_in_logit_entropy(token_layers: pd.DataFrame, entropy_layers: pd.DataFrame) -> pd.DataFrame:
    """replace entropy_resid with the logit-lens value for the same token and layer"""
    logit_values = entropy_layers[[*LAYER_KEY, "entropy_resid"]]
    merged = token_layers.drop(columns=["entropy_resid"]).merge(
        logit_values, on=LAYER_KEY, how="left", validate="many_to_one", indicator=True
    )
    missing = int((merged["_merge"] == "left_only").sum())
    if missing:
        raise ValueError(f"the logit-lens run lacks {missing} token layers that the run has")
    return merged.drop(columns=["_merge"])


def build_run_features(run_dir: str | Path, splits_csv: str | Path = SPLITS_CSV,
                       entropy_run_dir: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """feature table plus metadata naming the run, model, lens and denominators

    a tuned-lens run needs its logit-lens twin in entropy_run_dir for the residual entropy
    """
    run = Path(run_dir)
    manifest = read_manifest(run)
    answers = pd.read_parquet(run / "answers.parquet")
    token_layers = pd.read_parquet(run / "token_layers.parquet")
    check_run_labels(run, manifest, answers, token_layers)
    entropy_source = None
    if entropy_run_dir is not None:
        entropy_run = Path(entropy_run_dir)
        entropy_manifest = read_manifest(entropy_run)
        entropy_answers = pd.read_parquet(entropy_run / "answers.parquet")
        entropy_layers = pd.read_parquet(entropy_run / "token_layers.parquet")
        check_run_labels(entropy_run, entropy_manifest, entropy_answers, entropy_layers)
        check_paired_runs(manifest, answers, entropy_manifest, entropy_answers)
        token_layers = swap_in_logit_entropy(token_layers, entropy_layers)
        entropy_source = {"run_id": entropy_manifest.get("run_id"), "lens": entropy_manifest["lens"]}
    elif manifest["lens"] != ENTROPY_LENS:
        raise ValueError(
            f"{run} reads the residual stream with the {manifest['lens']} lens, pass its logit-lens run "
            "as entropy_run_dir so all three entropies come from the logit lens"
        )
    num_layers = int(manifest["num_layers"])
    table = build_feature_table(answers, token_layers, num_layers)
    table = add_logprob_feature(table, answers)
    split_source = "answers.parquet split column"
    if manifest.get("split") == "pilot":
        expected_hash = manifest.get("splits_file_sha256")
        if expected_hash is not None and sha256_file(splits_csv) != expected_hash:
            raise ValueError(f"{splits_csv} differs from the splits file the run used (sha256)")
        splits = pd.read_csv(splits_csv, dtype={"question_id": str})
        table = resolve_pilot_splits(table, splits)
        split_source = "pilot flags in splits.csv"

    source, missing = run_source(manifest)
    meta = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "variants": list(VARIANTS),
        "num_layers": num_layers,
        "answers": len(answers),
        "records": len(table),
        "status_counts": status_counts(table).to_dict("records"),
        "split_source": split_source,
        "source": source,
        "missing_source_fields": missing,
        "entropy_lens": ENTROPY_LENS,
        "entropy_source": entropy_source,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
    }
    return table, meta


def write_run_features(run_dir: str | Path, out_dir: str | Path | None = None,
                       splits_csv: str | Path = SPLITS_CSV, entropy_run_dir: str | Path | None = None) -> dict:
    """write features.parquet and features_meta.json, into the run directory by default"""
    out = Path(out_dir) if out_dir is not None else Path(run_dir)
    table, meta = build_run_features(run_dir, splits_csv, entropy_run_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "features.parquet", index=False)
    (out / "features_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
