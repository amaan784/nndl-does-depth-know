"""Failure audit on dev data.

    python scripts/audit.py sample --root /content/drive/MyDrive/ddk/outputs --out data/audit.csv
    python scripts/audit.py summarize --audit data/audit.csv --out data/audit_summary.json

sample draws 25 exact-match failures per (model, split) from the fp16 greedy logit-lens fit and
val runs under --root and writes them with empty label and reason columns. It refuses to
overwrite a file that already has labels.

summarize validates the labels (clear_error, paraphrase or ambiguous, each with a reason),
compares them with the lenient rule, and records the grader hash that freezes it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ddk.audit import audit_runs, sample_failures, summarize, validate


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
        if out.exists() and pd.read_csv(out, keep_default_na=False)["label"].astype(str).str.strip().ne("").any():
            sys.exit(f"{out} already has labels, refusing to overwrite")
        runs = audit_runs(args.root)
        if len(runs) != 4:
            sys.exit(f"expected 4 runs (2 models x fit, val) under {args.root}, found {[r.name for r in runs]}")
        df = sample_failures([pd.read_parquet(r / "answers.parquet") for r in runs])
        df.to_csv(out, index=False)
        print(f"wrote {len(df)} failures from {[r.name for r in runs]} to {out}")
    else:
        df = pd.read_csv(args.audit, keep_default_na=False)
        problems = validate(df)
        if problems:
            print("\n".join(problems[:20]))
            sys.exit(f"{len(problems)} problems in {args.audit}")
        summary = summarize(df)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
