from pathlib import Path

import pandas as pd
import pytest

from ddk.data.splits import SplitSizes, dedupe, ids_for, load_split_file, make_splits, validate_splits

SMALL = SplitSizes(fit=10, val=10, test=30, pilot=5, lens=20)
VAL_IDS = [f"v{i}" for i in range(100)]
TRAIN_IDS = [f"t{i}" for i in range(100)]
SPLITS_CSV = Path(__file__).resolve().parents[1] / "data" / "splits.csv"


def _row(qid, q="q", value="a", aliases=("a",)):
    return {"question_id": qid, "question": q, "answer": {"value": value, "aliases": list(aliases)}}


def test_counts_unique_disjoint():
    df = make_splits(VAL_IDS, TRAIN_IDS, seed=1, sizes=SMALL)
    validate_splits(df, SMALL)
    sets = {s: set(ids_for(df, s)) for s in ("fit", "val", "test", "lens")}
    for a in sets:
        for b in sets:
            if a < b:
                assert not sets[a] & sets[b], (a, b)


def test_pilot_inside_fit_and_val():
    df = make_splits(VAL_IDS, TRAIN_IDS, seed=1, sizes=SMALL)
    pilot = set(ids_for(df, "pilot"))
    assert len(pilot) == SMALL.pilot
    assert pilot <= set(ids_for(df, "fit")) | set(ids_for(df, "val"))


def test_deterministic_and_order_independent():
    a = make_splits(VAL_IDS, TRAIN_IDS, seed=7, sizes=SMALL)
    b = make_splits(list(reversed(VAL_IDS)), list(reversed(TRAIN_IDS)), seed=7, sizes=SMALL)
    pd.testing.assert_frame_equal(a, b)


def test_seed_changes_assignment():
    a = make_splits(VAL_IDS, TRAIN_IDS, seed=1, sizes=SMALL)
    b = make_splits(VAL_IDS, TRAIN_IDS, seed=2, sizes=SMALL)
    assert ids_for(a, "test") != ids_for(b, "test")


def test_pool_too_small():
    with pytest.raises(ValueError, match="validation pool"):
        make_splits(VAL_IDS[:10], TRAIN_IDS, seed=1, sizes=SMALL)


def test_validate_catches_overlap():
    df = make_splits(VAL_IDS, TRAIN_IDS, seed=1, sizes=SMALL)
    df.loc[df.index[0], "question_id"] = df.loc[df.index[-1], "question_id"]
    with pytest.raises(AssertionError, match="duplicate"):
        validate_splits(df, SMALL)


def test_dedupe_collapses_identical_and_drops_conflicts():
    rows = [
        _row("a"), _row("a"),                       # identical repeat -> kept once
        _row("b"), _row("b", value="other"),        # conflicting -> excluded
        _row("c"),
    ]
    kept, excluded = dedupe(rows)
    assert sorted(kept) == ["a", "c"]
    assert excluded == ["b"]


@pytest.mark.skipif(not SPLITS_CSV.exists(), reason="splits.csv not generated")
def test_committed_split_file_is_valid():
    df = load_split_file(str(SPLITS_CSV))  # validates full-size counts
    assert len(ids_for(df, "pilot")) == 200
