"""semantic entropy for the fixed test subset, from a sampled run (10 answers at temperature 1.0)

    python scripts/semantic_entropy.py --run-dir outputs/<sampled_run> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json

from ddk.semantic_entropy import NLI_MODEL, NliEntailment, write_semantic_entropy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="a sampled run over the subset questions")
    parser.add_argument("--subset", default="data/semantic_subset.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--nli-model", default=NLI_MODEL)
    parser.add_argument("--nli-revision", default=None, help="a hub commit, the loaded one is recorded")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    entails = NliEntailment(args.nli_model, args.nli_revision, args.device)
    meta = write_semantic_entropy(args.run_dir, args.subset, args.out_dir, entails)
    print(json.dumps({"questions": meta["questions"], "nli_model": meta["nli_model"],
                      "nli_revision": meta["nli_revision"]}))


if __name__ == "__main__":
    main()
