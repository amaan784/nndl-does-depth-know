"""build features.parquet and features_meta.json for one cached run directory"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ddk.baselines import add_logprob_feature
from ddk.config import CACHE_SCHEMA_VERSION
from ddk.features import VARIANTS, build_feature_table, status_counts
from ddk.run import git_state, sha256_file

FEATURE_SCHEMA_VERSION = 1
SPLITS_CSV = Path(__file__).resolve().parents[1] / "data" / "splits.csv"
SOURCE_FIELDS = (
    "run_id", "model_name", "model_revision", "tokenizer_revision", "precision", "split",
    "seed", "lens", "cache_schema_version", "num_layers", "dataset_revision", "splits_file_sha256",
)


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


def build_run_features(run_dir: str | Path, splits_csv: str | Path = SPLITS_CSV) -> tuple[pd.DataFrame, dict]:
    """feature table plus metadata naming the run, model, lens and denominators"""
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    if "lens" not in manifest:
        raise ValueError(f"{run} has no cache yet, run scripts/cache.py first")
    if manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"{run} uses cache schema {manifest.get('cache_schema_version')}, "
            f"features expect {CACHE_SCHEMA_VERSION}"
        )

    answers = pd.read_parquet(run / "answers.parquet")
    token_layers = pd.read_parquet(run / "token_layers.parquet")
    check_run_labels(run, manifest, answers, token_layers)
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
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **git_state(),
    }
    return table, meta


def write_run_features(run_dir: str | Path, out_dir: str | Path | None = None,
                       splits_csv: str | Path = SPLITS_CSV) -> dict:
    """write features.parquet and features_meta.json, into the run directory by default"""
    out = Path(out_dir) if out_dir is not None else Path(run_dir)
    table, meta = build_run_features(run_dir, splits_csv)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "features.parquet", index=False)
    (out / "features_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
