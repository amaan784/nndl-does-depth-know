"""Failure audit on dev data.

    python scripts/audit.py sample --root /content/drive/MyDrive/ddk/outputs --out data/audit.csv
    python scripts/audit.py summarize --audit data/audit.csv --out data/audit_summary.json

sample draws 25 strict failures per (model, split) from the fp16 greedy logit-lens fit and val
runs under --root. It writes the CSV with empty label and reason columns and, next to it,
audit_sample.json with the source runs, stratum sizes and a hash of the sampled rows. It refuses
runs graded by another grader version and never overwrites a file that has labels.

summarize checks the CSV holds exactly the sampled rows, validates the labels (clear_error,
paraphrase or ambiguous, each with a reason), regrades every row with the current grader, and
writes the summary that freezes the grader's behavior on these rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ddk.audit import audit_runs, check_grader_versions, sample_failures, summarize, validate


def meta_path(csv: Path) -> Path:
    return csv.with_name("audit_sample.json")


def has_labels(path: Path) -> bool:
    try:
        df = pd.read_csv(path, keep_default_na=False)
    except Exception as e:
        sys.exit(f"{path} exists but cannot be read as CSV ({e}). Move it away first")
    if "label" not in df:
        sys.exit(f"{path} exists but has no label column. Move it away first")
    return df["label"].astype(str).str.strip().ne("").any()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default="data/audit.csv")
    m = sub.add_parser("summarize")
    m.add_argument("--audit", default="data/audit.csv")
    m.add_argument("--out", default="data/audit_summary.json")
    args = ap.parse_args()

    if args.cmd == "sample":
        out = Path(args.out)
        if out.exists() and has_labels(out):
            sys.exit(f"{out} already has labels, refusing to overwrite")
        runs = audit_runs(args.root)
        if len(runs) != 4:
            sys.exit(f"expected 4 runs (2 models x fit, val) under {args.root}, found {[r.name for r in runs]}")
        try:
            check_grader_versions([json.loads((r / "manifest.json").read_text()) for r in runs])
        except ValueError as e:
            sys.exit(str(e))
        df, meta = sample_failures([pd.read_parquet(r / "answers.parquet") for r in runs])
        # the folder may not exist yet, as on a fresh modal volume
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        meta_path(out).write_text(json.dumps(meta, indent=2) + "\n")
        print(f"wrote {len(df)} failures from {meta['runs']} to {out} and {meta_path(out)}")
    else:
        audit = Path(args.audit)
        if not meta_path(audit).exists():
            sys.exit(f"{meta_path(audit)} is missing. It is written by the sample step and must sit next to the CSV")
        meta = json.loads(meta_path(audit).read_text())
        df = pd.read_csv(audit, keep_default_na=False)
        problems = validate(df, meta)
        if problems:
            print("\n".join(problems[:20]))
            sys.exit(f"{len(problems)} problems in {audit}")
        summary = summarize(df, meta)
        summary_path = Path(args.out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
