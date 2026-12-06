"""build features.parquet and features_meta.json for one cached run directory"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ddk.baselines import add_logprob_feature
from ddk.config import CACHE_SCHEMA_VERSION
from ddk.features import VARIANTS, build_feature_table, status_counts
from ddk.run import git_state

FEATURE_SCHEMA_VERSION = 1
SPLITS_CSV = Path(__file__).resolve().parents[1] / "data" / "splits.csv"
SOURCE_FIELDS = (
    "run_id", "model_name", "model_revision", "tokenizer_revision", "precision", "split",
    "seed", "lens", "cache_schema_version", "num_layers",
)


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
    num_layers = int(manifest["num_layers"])
    table = build_feature_table(answers, token_layers, num_layers)
    table = add_logprob_feature(table, answers)
    split_source = "manifest"
    if manifest.get("split") == "pilot":
        splits = pd.read_csv(splits_csv, dtype={"question_id": str})
        table = resolve_pilot_splits(table, splits)
        split_source = "pilot flags in splits.csv"

    source = {}
    for field in SOURCE_FIELDS:
        source[field] = manifest.get(field)
    meta = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "variants": list(VARIANTS),
        "num_layers": num_layers,
        "answers": len(answers),
        "records": len(table),
        "status_counts": status_counts(table).to_dict("records"),
        "split_source": split_source,
        "source": source,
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
