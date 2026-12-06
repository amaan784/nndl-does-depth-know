"""freeze the validation-selected detector with what reproduces it, then score new records"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ddk.detector import SELECTION_RULE, LogisticDetector, select_best
from ddk.features import ANSWER_KEY, LABEL_COLUMNS
from ddk.run import git_state

# 2: prespecified detectors, frozen metric settings, feature schema and both runs' sources
FROZEN_SCHEMA_VERSION = 2
POSITIVE_CLASS = "wrong answer"
MATCHED_FIELDS = ("model_name", "model_revision", "lens", "num_layers", "feature_schema_version")
# read from the top of features_meta.json, every other matched field from its source
TOP_LEVEL_FIELDS = ("num_layers", "feature_schema_version")
METRIC_SETTINGS = {
    "auroc": "wrong answer outranks correct answer, ties count half, one class gives nan",
    "risk_coverage": "accept the lowest risk first, tied scores together",
    "bootstrap_replicates": 1000,
    "bootstrap_confidence": 0.95,
    "bootstrap_unit": "question id, every method on the same draws",
    "reference": "confidence",
}


@dataclass
class FrozenDetector:
    """one model's frozen choices: token position, columns, scaling, coefficients, metric"""

    model_name: str
    model_revision: str
    lens: str
    num_layers: int
    feature_schema_version: int
    variant: str
    feature_set: str
    label: str
    seed: int
    detector: LogisticDetector
    validation: list
    fit_run: str
    val_run: str
    fit_source: dict
    val_source: dict
    positive_class: str = POSITIVE_CLASS
    selection_rule: dict | None = None
    prespecified: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=lambda: dict(METRIC_SETTINGS))
    frozen_schema_version: int = FROZEN_SCHEMA_VERSION
    created_utc: str = ""
    git_commit: str | None = None
    git_dirty: bool | None = None


def _source_field(meta: dict, name: str):
    if name in TOP_LEVEL_FIELDS:
        return meta.get(name)
    return meta["source"][name]


def freeze(detector: LogisticDetector, selected: pd.Series, comparison: pd.DataFrame, fit_meta: dict,
           val_meta: dict, label: str, seed: int, rule: dict = SELECTION_RULE,
           prespecified: dict | None = None) -> FrozenDetector:
    """record the winner with its validation table, refusing fit and val from different models

    seed is the held-out bootstrap seed, since fitting itself is deterministic, and
    prespecified holds the other detectors of the selected variant, reported on held-out too
    """
    for name in MATCHED_FIELDS:
        if _source_field(fit_meta, name) != _source_field(val_meta, name):
            raise ValueError(f"fit and val features differ in {name}, one detector belongs to one model")
    winner = select_best(comparison, rule)
    chosen = (str(selected["variant"]), str(selected["feature_set"]))
    if (str(winner["variant"]), str(winner["feature_set"])) != chosen:
        raise ValueError(f"selected {chosen} but the rule picks {(winner['variant'], winner['feature_set'])}")
    if len(detector.columns) != int(selected["n_features"]):
        raise ValueError(f"the detector has {len(detector.columns)} columns, "
                         f"the selected set has {int(selected['n_features'])}")
    git = git_state()
    return FrozenDetector(
        model_name=fit_meta["source"]["model_name"],
        model_revision=fit_meta["source"]["model_revision"],
        lens=fit_meta["source"]["lens"],
        num_layers=int(fit_meta["num_layers"]),
        feature_schema_version=int(fit_meta["feature_schema_version"]),
        variant=str(selected["variant"]),
        feature_set=str(selected["feature_set"]),
        label=label,
        seed=int(seed),
        detector=detector,
        validation=comparison.to_dict("records"),
        fit_run=fit_meta["source"]["run_id"],
        val_run=val_meta["source"]["run_id"],
        fit_source=dict(fit_meta["source"]),
        val_source=dict(val_meta["source"]),
        selection_rule=dict(rule),
        prespecified=dict(prespecified or {}),
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_commit=git["git_commit"],
        git_dirty=git["git_dirty"],
    )


def save_frozen(frozen: FrozenDetector, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(asdict(frozen), sort_keys=False))


def load_frozen(path: str | Path) -> FrozenDetector:
    data = yaml.safe_load(Path(path).read_text())
    if data.get("frozen_schema_version") != FROZEN_SCHEMA_VERSION:
        raise ValueError(f"{path} has frozen schema {data.get('frozen_schema_version')}, "
                         f"expected {FROZEN_SCHEMA_VERSION}")
    data["detector"] = LogisticDetector(**data["detector"])
    prespecified = {}
    for name, saved in (data.get("prespecified") or {}).items():
        prespecified[name] = LogisticDetector(**saved)
    data["prespecified"] = prespecified
    return FrozenDetector(**data)


def check_features_match(frozen: FrozenDetector, features_meta: dict) -> None:
    """features must come from the model, lens, layer count and schema the detector was frozen for"""
    for name in MATCHED_FIELDS:
        found = _source_field(features_meta, name)
        expected = getattr(frozen, name)
        if found != expected:
            raise ValueError(f"features have {name} {found!r} but the detector was frozen for {expected!r}")


def score_records(frozen: FrozenDetector, table: pd.DataFrame, features_meta: dict) -> pd.DataFrame:
    """error risk for the frozen variant's records, nan with the status kept when not ok"""
    check_features_match(frozen, features_meta)
    rows = table[table["variant"] == frozen.variant].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"no records for the frozen variant {frozen.variant!r}")

    scored = rows[[*ANSWER_KEY, "split", *LABEL_COLUMNS, "status"]].copy()
    scored["risk"] = np.nan
    usable = rows["status"] == "ok"
    if usable.any():
        scored.loc[usable, "risk"] = frozen.detector.risk(rows[usable])
    scored["variant"] = frozen.variant
    scored["feature_set"] = frozen.feature_set
    return scored
