"""compare the frozen detectors on TriviaQA and Natural Questions

    python scripts/transfer.py --trivia <main_table_dir> --nq <nq_table_dir> --out-dir results/transfer

both folders come from scripts/main_table.py, the second with --splits data/nq_open.csv
"""

from __future__ import annotations

import argparse

from ddk.transfer import write_transfer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trivia", required=True, help="the main table folder of the TriviaQA test split")
    parser.add_argument("--nq", required=True, help="the main table folder of the Natural Questions runs")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()

    table = write_transfer(args.trivia, args.nq, args.out_dir, args.replicates)
    columns = ["model", "label", "method", "trivia_auroc", "nq_auroc", "change", "change_low", "change_high"]
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
