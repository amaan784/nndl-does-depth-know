"""The paper's numbers from saved files. Run from the repo root.

    # copy what the paper cites from the Drive handover (or the Modal volume) into results/
    python scripts/paper_numbers.py collect --outputs /path/to/ddk-outputs

    # rewrite paper/numbers.tex (the local draft, not in git) from data/, configs/, the grader and results/
    python scripts/paper_numbers.py write

    # exit 1 if paper/numbers.tex is out of date
    python scripts/paper_numbers.py write --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddk.paper_numbers import collect, paper_numbers, render  # noqa: E402

NUMBERS_TEX = ROOT / "paper" / "numbers.tex"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="copy the cited result files into results/")
    c.add_argument("--outputs", required=True, type=Path, help="a ddk-outputs folder")
    c.add_argument("--results", type=Path, default=ROOT / "results")
    w = sub.add_parser("write", help="rewrite paper/numbers.tex")
    w.add_argument("--check", action="store_true", help="only report whether numbers.tex is current")
    w.add_argument("--out", type=Path, default=NUMBERS_TEX)
    args = parser.parse_args(argv)

    if args.command == "collect":
        written = collect(args.outputs, args.results, ROOT / "data" / "splits.csv", ROOT / "configs")
        for path in written:
            print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        return 0

    text = render(paper_numbers(ROOT))
    if args.check:
        if not args.out.exists() or args.out.read_text() != text:
            print(f"{args.out} is out of date: run python scripts/paper_numbers.py write", file=sys.stderr)
            return 1
        print(f"{args.out} is current")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    # the header comment names the macro once too
    pending = text.count("}{\\pending{")
    print(f"wrote {args.out} ({text.count(chr(92) + 'newcommand')} macros, {pending} pending)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
