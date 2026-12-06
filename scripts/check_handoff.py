"""Check finished runs from their files alone, the way the detector will read them.

    python scripts/check_handoff.py --run-dir outputs/qwen25-1.5b_fp16_pilot [--run-dir ...]
    python scripts/check_handoff.py --root /content/drive/MyDrive/ddk/outputs

--root checks every run directory under it, and also checks each <run>_tuned against <run>.
Writes handoff_check.json into each run directory. Exits 1 if any check fails.
Loads only the tokenizer (for span checks), not the model. --no-tokenizer skips those.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ddk.cache_run import _atomic_text
from ddk.handoff import check_pair, check_run


def run_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/manifest.json") if (p.parent / "token_layers.parquet").exists())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--root", help="check every finished run under this directory")
    ap.add_argument("--no-tokenizer", action="store_true", help="skip span checks (no download)")
    args = ap.parse_args()
    dirs = [Path(d) for d in args.run_dir] + (run_dirs(Path(args.root)) if args.root else [])
    if not dirs:
        ap.error("no finished run directories given or found")

    tokenizers = {}
    ok = True
    for d in dirs:
        tok = None
        if not args.no_tokenizer:
            from ddk.models import load_tokenizer

            man = json.loads((d / "manifest.json").read_text())
            key = (man["model_name"], man["tokenizer_revision"])
            if key not in tokenizers:
                tokenizers[key] = load_tokenizer(*key)
            tok = tokenizers[key]
        report = check_run(d, tok)
        if d.name.endswith("_tuned") and (d.parent / d.name[: -len("_tuned")]).exists():
            pair = check_pair(d.parent / d.name[: -len("_tuned")], d)
            report["checks"].append(pair)
            report["passed"] = report["passed"] and pair["passed"]
        _atomic_text(json.dumps(report, indent=2) + "\n", d / "handoff_check.json")
        ok &= report["passed"]
        status = "PASS" if report["passed"] else "FAIL"
        print(f"{status} {d.name}: {report['answers']} answers, {report['token_layers']} layer rows")
        for c in report["checks"]:
            if not c["passed"]:
                print(f"    {c['check']}: {c['failures']} of {c['checked']} failed, e.g. {c['examples'][:2]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
