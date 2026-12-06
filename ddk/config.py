"""Run configuration: one YAML file fully describes a generation/cache run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from ddk.device import PRECISIONS

CACHE_SCHEMA_VERSION = 1


@dataclass
class ModelConfig:
    name: str
    revision: str = "main"  # pin to a commit hash before the main run
    precision: str = "fp16"


@dataclass
class DecodingConfig:
    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float = 1.0
    num_samples: int = 1


@dataclass
class DataConfig:
    dataset: str = "mandarjoshi/trivia_qa"
    subset: str = "rc.nocontext"
    splits_file: str = "data/splits.csv"
    split: str = "pilot"  # pilot | fit | val | test


@dataclass
class RunConfig:
    run_id: str
    model: ModelConfig
    data: DataConfig = field(default_factory=DataConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    seed: int = 0
    device: str = "auto"  # auto | cuda | mps | cpu
    output_dir: str = "outputs"
    batch_size: int = 8  # fixed per run: fp16 outputs depend on batch composition
    checkpoint_every: int = 500  # questions per checkpoint. Batches are cut within each chunk
    cache_schema_version: int = CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.model.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.model.precision!r}")
        if self.data.split not in ("pilot", "fit", "val", "test"):
            raise ValueError(f"unknown split {self.data.split!r}")
        if self.decoding.num_samples > 1 and not self.decoding.do_sample:
            raise ValueError("num_samples > 1 requires do_sample: true")
        if self.decoding.num_samples < 1 or self.decoding.max_new_tokens < 1:
            raise ValueError("num_samples and max_new_tokens must be positive")
        if self.decoding.do_sample and not self.decoding.temperature > 0:
            raise ValueError("sampling needs temperature > 0")
        if self.batch_size < 1 or self.checkpoint_every < 1:
            raise ValueError("batch_size and checkpoint_every must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls, raw: dict[str, Any] | None):
    raw = raw or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    sub = {
        "model": _build(ModelConfig, raw.pop("model", None)),
        "data": _build(DataConfig, raw.pop("data", None)),
        "decoding": _build(DecodingConfig, raw.pop("decoding", None)),
    }
    known = {f.name for f in fields(RunConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown top-level keys: {sorted(unknown)}")
    return RunConfig(**raw, **sub)


def save_config(cfg: RunConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
