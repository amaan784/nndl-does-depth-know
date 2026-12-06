"""freeze the validation-selected detector with what reproduces it, then score new records"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ddk.detector import SELECTION_RULE, LogisticDetector, select_best
from ddk.features import ANSWER_KEY, LABEL_COLUMNS
from ddk.run import git_state

FROZEN_SCHEMA_VERSION = 1
POSITIVE_CLASS = "wrong answer"
MATCHED_FIELDS = ("model_name", "model_revision", "lens", "num_layers", "feature_schema_version")
# read from the top of features_meta.json, every other matched field from its source
TOP_LEVEL_FIELDS = ("num_layers", "feature_schema_version")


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
    frozen_schema_version: int = FROZEN_SCHEMA_VERSION
    created_utc: str = ""
    git_commit: str | None = None
    git_dirty: bool | None = None


def _source_field(meta: dict, field: str):
    if field in TOP_LEVEL_FIELDS:
        return meta.get(field)
    return meta["source"][field]


def freeze(detector: LogisticDetector, selected: pd.Series, comparison: pd.DataFrame, fit_meta: dict,
           val_meta: dict, label: str, seed: int, rule: dict = SELECTION_RULE) -> FrozenDetector:
    """record the winner with its validation table, refusing fit and val from different models

    seed is the held-out bootstrap seed, since fitting itself is deterministic
    """
    for field in MATCHED_FIELDS:
        if _source_field(fit_meta, field) != _source_field(val_meta, field):
            raise ValueError(f"fit and val features differ in {field}, one detector belongs to one model")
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
    return FrozenDetector(**data)


def score_records(frozen: FrozenDetector, table: pd.DataFrame, features_meta: dict) -> pd.DataFrame:
    """error risk for the frozen variant's records, nan with the status kept when not ok"""
    for field in MATCHED_FIELDS:
        found = _source_field(features_meta, field)
        expected = getattr(frozen, field)
        if found != expected:
            raise ValueError(f"features have {field} {found!r} but the detector was frozen for {expected!r}")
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
