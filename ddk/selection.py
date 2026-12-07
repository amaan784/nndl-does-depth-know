"""fit on the fit split, choose on validation and freeze, all from saved feature directories"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from ddk.baselines import READOUTS, candidate_feature_sets
from ddk.detector import DEFAULT_L2, LABEL, SELECTION_RULE, compare_on_validation, select_best
from ddk.feature_run import FEATURE_SCHEMA_VERSION
from ddk.features import VARIANTS
from ddk.scorer import METRIC_SETTINGS, POSITIVE_CLASS, FrozenDetector, freeze, save_frozen


def load_features(features_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    folder = Path(features_dir)
    meta = json.loads((folder / "features_meta.json").read_text())
    if meta.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError(f"{folder} has feature schema {meta.get('feature_schema_version')}, "
                         f"expected {FEATURE_SCHEMA_VERSION}")
    return pd.read_parquet(folder / "features.parquet"), meta


def feature_spec(num_layers: int, label: str, l2: float, variants=VARIANTS) -> dict:
    """every choice made before looking at validation, written next to the results"""
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "num_layers": num_layers,
        "variants": list(variants),
        "feature_sets": candidate_feature_sets(num_layers),
        "scalars_plus_readout": f"d, f and r added to each variant's best of {list(READOUTS)}",
        "label": label,
        "positive_class": POSITIVE_CLASS,
        "detector": "l2 logistic regression, scaling learned on fit records",
        "l2": l2,
        "selection_rule": dict(SELECTION_RULE),
        "metrics": dict(METRIC_SETTINGS),
    }


def select_and_freeze(fit_dir: str | Path, val_dir: str | Path, out_dir: str | Path, seed: int,
                      label: str = LABEL, l2: float = DEFAULT_L2, variants=VARIANTS) -> FrozenDetector:
    """write feature_spec.yaml first, then validation_results.csv and frozen_config.yaml"""
    fit_table, fit_meta = load_features(fit_dir)
    val_table, val_meta = load_features(val_dir)
    num_layers = int(fit_meta["num_layers"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = feature_spec(num_layers, label, l2, variants)
    (out / "feature_spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))

    comparison, detectors = compare_on_validation(fit_table, val_table, spec["feature_sets"], variants, label, l2)
    comparison.to_csv(out / "validation_results.csv", index=False)
    selected = select_best(comparison)
    variant = str(selected["variant"])
    prespecified = {}
    for (candidate_variant, name), detector in detectors.items():
        if candidate_variant == variant:
            prespecified[name] = detector
    winner = detectors[(variant, str(selected["feature_set"]))]
    frozen = freeze(winner, selected, comparison, fit_meta, val_meta, label, seed, rule=SELECTION_RULE,
                    prespecified=prespecified)
    save_frozen(frozen, out / "frozen_config.yaml")
    return frozen
