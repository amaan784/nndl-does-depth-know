"""Check finished runs from their files alone, the way the detector will read them.

    python scripts/check_handoff.py --root /content/drive/MyDrive/ddk/outputs [--recompute 5]
    python scripts/check_handoff.py --run-dir outputs/qwen25-1.5b_fp16_pilot [--run-dir ...]

--root checks every run directory under it and checks each <run>_tuned against <run>.
Unfinished runs fail. Runs without a cache (--no-cache) are listed and skipped.
Writes handoff_check.json into each checked run directory, also when the check crashes.
Exits 1 if any run fails.

Loads only the tokenizer for the span checks (--no-tokenizer skips them). --recompute N
also loads the model (and the tuned lens) and re-runs the cache for N answers per run,
which is the only check that sees values stored under the wrong layer or token. Run it
from the repo root, so data/splits.csv is found.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from ddk.cache_run import _atomic_text
from ddk.handoff import check_pair, check_run


def find_runs(root: Path) -> list[Path]:
    return sorted({p.parent for name in ("manifest.json", "progress.json") for p in root.glob(f"*/{name}")})


def status(d: Path) -> str:
    """finished | unfinished | no_cache"""
    prog = d / "progress.json"
    if prog.exists() and not json.loads(prog.read_text()).get("finalized"):
        return "unfinished"
    if not (d / "manifest.json").exists() or not (d / "answers.parquet").exists():
        return "unfinished"
    return "finished" if (d / "token_layers.parquet").exists() else "no_cache"


class Models:
    """Tokenizers, models and lenses, loaded once per model and lens."""

    def __init__(self, device: str, lens_dir: str | None):
        self.device, self.lens_dir = device, lens_dir
        self.tokenizers, self.models, self.lenses = {}, {}, {}

    def tokenizer(self, man):
        from ddk.models import load_tokenizer

        key = (man["model_name"], man.get("tokenizer_revision") or man["model_revision"])
        if key not in self.tokenizers:
            self.tokenizers[key] = load_tokenizer(*key)
        return self.tokenizers[key]

    def model_and_lens(self, man):
        from ddk.config import ModelConfig
        from ddk.lens import LogitLens
        from ddk.models import load_model

        key = (man["model_name"], man["model_revision"], man["precision"])
        if key not in self.models:
            self.models = {key: load_model(ModelConfig(name=key[0], revision=key[1], precision=key[2]), self.device)}
            self.lenses = {}
        lm = self.models[key]
        if man.get("lens") != "tuned":
            return lm, LogitLens(lm.model)
        meta = man.get("lens_meta") or {}
        path = Path(meta.get("path", ""))
        if not (path / "lens_meta.json").exists() and self.lens_dir:
            path = Path(self.lens_dir) / path.name
        if not (path / "lens_meta.json").exists():
            raise FileNotFoundError(f"tuned lens {meta.get('path')!r} not found, pass --lens-dir")
        if str(path) not in self.lenses:
            from ddk.tuned_lens import load_lens

            lens = load_lens(path, lm.model, lm.name, lm.revision)
            if lens.meta["translators_sha256"] != meta.get("translators_sha256"):
                raise ValueError(f"lens at {path} is not the one the run used (sha256 differs)")
            self.lenses[str(path)] = lens
        return lm, self.lenses[str(path)]


def check_one(d: Path, models: Models, args) -> dict:
    man = json.loads((d / "manifest.json").read_text())
    tok = None if args.no_tokenizer else models.tokenizer(man)
    lm = lens = None
    if args.recompute:
        lm, lens = models.model_and_lens(man)
    report = check_run(d, tok, lm=lm, lens=lens, recompute=args.recompute, splits_file=args.splits_file)
    base = d.parent / d.name.removesuffix("_tuned")
    if d.name.endswith("_tuned"):
        if base.exists() and status(base) == "finished":
            pair = check_pair(base, d)
            report["checks"].append(pair)
            report["passed"] = report["passed"] and pair["passed"]
        else:
            report["pair_skipped"] = f"no finished logit run at {base.name}"
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--root", help="check every run under this directory")
    ap.add_argument("--no-tokenizer", action="store_true", help="skip span checks (no download)")
    ap.add_argument("--recompute", type=int, default=0, help="re-run the cache for N answers per run (loads the model)")
    ap.add_argument("--lens-dir", help="directory holding tuned lens checkpoints, if they moved since the run")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--splits-file", default="data/splits.csv")
    args = ap.parse_args()
    if args.recompute < 0:
        ap.error("--recompute must be 0 or more")
    if args.root and not Path(args.root).is_dir():
        ap.error(f"--root {args.root!r} is not a directory")
    dirs = [Path(d) for d in args.run_dir] + (find_runs(Path(args.root)) if args.root else [])
    if not dirs:
        ap.error(f"no run directories under {args.root!r}" if args.root else "give --root or --run-dir")

    models = Models(args.device, args.lens_dir)
    ok = True
    for d in dirs:
        st = status(d)
        if st == "no_cache":
            print(f"SKIP {d.name}: no token_layers (generation-only run)")
            continue
        if st == "unfinished":
            print(f"FAIL {d.name}: unfinished run (resume it with scripts/run.py)")
            ok = False
            continue
        try:
            report = check_one(d, models, args)
        except Exception as e:  # one unreadable run must not stop the others
            report = {"run_id": d.name, "passed": False, "error": f"{type(e).__name__}: {e}",
                      "traceback": traceback.format_exc(limit=3), "checks": []}
        _atomic_text(json.dumps(report, indent=2) + "\n", d / "handoff_check.json")
        ok &= report["passed"]
        if "error" in report:
            print(f"FAIL {d.name}: {report['error']}")
            continue
        extra = f", {report['recomputed']} recomputed" if report.get("recomputed") else ""
        print(f"{'PASS' if report['passed'] else 'FAIL'} {d.name}: {report['answers']} answers, "
              f"{report['token_layers']} layer rows{extra}")
        if report.get("pair_skipped"):
            print(f"    pair check skipped: {report['pair_skipped']}")
        for c in report["checks"]:
            if not c["passed"]:
                print(f"    {c['check']}: {c['failures']} of {c['checked']} failed, e.g. {c['examples'][:2]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
