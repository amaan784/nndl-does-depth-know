"""real runner output from the tiny models through the feature build and the pilot report

the other feature tests write their caches by hand, so these check that the cache the
runner writes is the cache the features read, for the logit lens and a saved tuned lens
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
from ddk.feature_run import build_run_features
from ddk.features import VARIANTS, layer_columns
from ddk.handoff import trajectory
from ddk.lens import LogitLens
from ddk.runner import run
from ddk.tuned_lens import TunedLens, load_lens, save_lens
from test_handoff import scripted_generate

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits.csv"
NUM_LAYERS = 3
# per split: two right, two wrong, one empty and one with no content word
TEXTS = ["Paris", "Lyon", "Paris", "Rome", "", "The"]
TRAJECTORY = layer_columns("traj", NUM_LAYERS)
RESID = layer_columns("ent_resid", NUM_LAYERS)
ATTN = layer_columns("ent_attn", NUM_LAYERS)
MLP = layer_columns("ent_mlp", NUM_LAYERS)


def quiet(message):
    return None


def pilot_config(output_dir, run_id):
    return RunConfig(run_id=run_id, model=ModelConfig(name="tiny"), data=DataConfig(split="pilot"),
                     decoding=DecodingConfig(max_new_tokens=6), output_dir=str(output_dir),
                     batch_size=4, checkpoint_every=4)


def pilot_questions(per_split):
    """the first pilot questions of each split, in file order"""
    splits = pd.read_csv(SPLITS, dtype={"question_id": str})
    pilot = splits[splits["pilot"] == 1]
    picked = []
    for split in ("fit", "val"):
        ids = pilot.loc[pilot["split"] == split, "question_id"].tolist()
        picked.extend(ids[:per_split])
    return picked


def scripted_records():
    """pilot records and the answer the scripted generator gives each one"""
    records = []
    texts = {}
    for index, question_id in enumerate(pilot_questions(len(TEXTS))):
        question = f"Name city {index}?"
        records.append({"question_id": question_id, "question": question, "aliases": ["Paris"]})
        texts[question] = [TEXTS[index % len(TEXTS)]]
    return records, texts


def saved_tuned_lens(lm, path):
    """random translators saved and loaded back, the way scripts/cache.py reads a lens"""
    torch.manual_seed(0)
    lens = TunedLens(lm.model, lm.num_layers, lm.model.config.hidden_size)
    with torch.no_grad():
        for translator in lens.translators:
            translator.weight.normal_(0, 0.05)
            translator.bias.normal_(0, 0.05)
    meta = {"model_name": lm.name, "model_revision": lm.revision, "model_precision": lm.precision,
            "passed": True}
    save_lens(lens, path, meta)
    return load_lens(path, lm.model, lm.name, lm.revision)


@pytest.fixture
def pilot_runs(tmp_path, tiny_lm):
    """a logit-lens and a tuned-lens pilot run of the same scripted answers"""
    records, texts = scripted_records()
    tuned_lens = saved_tuned_lens(tiny_lm, tmp_path / "lens")
    run(pilot_config(tmp_path, "p"), tiny_lm, records, lens=LogitLens(tiny_lm.model),
        generate_fn=scripted_generate(texts), log=quiet)
    run(pilot_config(tmp_path, "p_tuned"), tiny_lm, records, lens=tuned_lens,
        generate_fn=scripted_generate(texts), log=quiet)
    return tmp_path / "p", tmp_path / "p_tuned"


def expected_status(text, variant):
    if text == "":
        return "empty_answer"
    if text == "The" and variant == "first_content":
        return "no_content_token"
    return "ok"


def depth_flips_patience(top_tokens):
    """d, f and r for one token, recomputed from the plan's definitions"""
    count = len(top_tokens)
    final = top_tokens[-1]
    settled_from = count
    while settled_from > 1 and top_tokens[settled_from - 2] == final:
        settled_from -= 1
    flips = 0
    longest = 1
    current = 1
    for index in range(1, count):
        if top_tokens[index] == top_tokens[index - 1]:
            current += 1
        else:
            flips += 1
            current = 1
        longest = max(longest, current)
    return [settled_from / count, float(flips), longest / count]


def token_values(token_layers, question_id, sample_idx, token_index):
    """one token's cached values in the order of the feature columns"""
    trace = trajectory(token_layers, question_id, sample_idx, token_index)
    assert trace["layer"].tolist() == list(range(1, NUM_LAYERS + 1))
    probabilities = trace["p_final_token"].tolist()
    values = [probabilities[-1], *probabilities]
    for column in ("entropy_resid", "entropy_attn", "entropy_mlp"):
        values.extend(trace[column].tolist())
    values.extend(depth_flips_patience(trace["top_token_id"].tolist()))
    return values


def test_logit_run_gives_every_answer_a_record_per_variant(pilot_runs):
    logit_run, _ = pilot_runs
    manifest = json.loads((logit_run / "manifest.json").read_text())
    answers = pd.read_parquet(logit_run / "answers.parquet")
    table, meta = build_run_features(logit_run)
    assert len(answers) == 2 * len(TEXTS)
    assert len(table) == len(answers) * len(VARIANTS)

    texts = answers.set_index("question_id")["raw_output"]
    splits = pd.read_csv(SPLITS, dtype={"question_id": str}).set_index("question_id")["split"]
    for _, record in table.iterrows():
        assert record["status"] == expected_status(texts[record["question_id"]], record["variant"])
        assert record["split"] == splits[record["question_id"]]
    assert meta["split_source"] == "pilot flags in splits.csv"

    # the meta names the run the runner wrote, with no field left empty
    for field in ("run_id", "model_name", "model_revision", "precision", "seed", "lens",
                  "num_layers", "cache_schema_version", "splits_file_sha256"):
        assert meta["source"][field] == manifest[field]
    assert meta["missing_source_fields"] == []
    assert meta["entropy_source"] is None


def test_features_match_the_cached_layer_trace(pilot_runs):
    logit_run, _ = pilot_runs
    table, _ = build_run_features(logit_run)
    token_layers = pd.read_parquet(logit_run / "token_layers.parquet")
    answers = pd.read_parquet(logit_run / "answers.parquet").set_index("question_id")
    columns = ["final_conf", *TRAJECTORY, *RESID, *ATTN, *MLP, "d", "f", "r"]
    usable = table[table["status"] == "ok"]
    assert set(usable["variant"]) == set(VARIANTS)

    for _, record in usable.iterrows():
        answer = answers.loc[record["question_id"]]
        sample_idx = int(record["sample_idx"])
        # the tokens each variant should read, taken from the answer row and not the table
        if record["variant"] == "aggregate":
            tokens = list(range(int(answer["answer_token_start"]), int(answer["answer_token_end"])))
        elif record["variant"] == "last_token":
            tokens = [int(answer["answer_token_end"]) - 1]
        else:
            tokens = [int(answer["first_content_token_idx"])]
        per_token = []
        for token_index in tokens:
            per_token.append(token_values(token_layers, record["question_id"], sample_idx, token_index))
        # the aggregate record averages every answer token element-wise
        expected = np.mean(np.asarray(per_token, dtype=float), axis=0)
        np.testing.assert_allclose(record[columns].to_numpy(dtype=float), expected, rtol=1e-6)
        assert record["mean_logprob"] == pytest.approx(answer["mean_answer_logprob"], rel=1e-6)


def test_tuned_run_reads_entropy_from_its_logit_run(pilot_runs, tmp_path):
    logit_run, tuned_run = pilot_runs
    logit_table, _ = build_run_features(logit_run)
    tuned_table, meta = build_run_features(tuned_run, entropy_run_dir=logit_run)
    key = ["question_id", "sample_idx", "variant"]
    merged = tuned_table.merge(logit_table, on=key, suffixes=("_tuned", "_logit"), validate="one_to_one")
    assert len(merged) == len(logit_table)
    assert (merged["status_tuned"] == merged["status_logit"]).all()
    usable = merged[merged["status_tuned"] == "ok"]

    # all three entropies come from the logit lens in both tables
    for column in [*RESID, *ATTN, *MLP]:
        np.testing.assert_allclose(usable[f"{column}_tuned"], usable[f"{column}_logit"], rtol=1e-6)
    # the last layer is never translated, so only the earlier layers move
    np.testing.assert_allclose(usable["final_conf_tuned"], usable["final_conf_logit"], rtol=1e-5)
    assert not np.allclose(usable["traj_01_tuned"], usable["traj_01_logit"])

    # the swap matters, the tuned run's own residual entropy differs
    tuned_layers = pd.read_parquet(tuned_run / "token_layers.parquet")
    early = tuned_layers[tuned_layers["layer"] == 1]
    logit_layers = pd.read_parquet(logit_run / "token_layers.parquet")
    paired = early.merge(logit_layers, on=["question_id", "sample_idx", "answer_token_index", "layer"])
    assert not np.allclose(paired["entropy_resid_x"], paired["entropy_resid_y"])

    weights = (tmp_path / "lens" / "translators.safetensors").read_bytes()
    assert meta["source"]["lens"] == "tuned"
    assert meta["source"]["lens_sha256"] == hashlib.sha256(weights).hexdigest()
    assert meta["entropy_source"] == {"run_id": "p", "lens": "logit"}


def test_tuned_run_without_its_logit_run_is_refused(pilot_runs):
    _, tuned_run = pilot_runs
    with pytest.raises(ValueError, match="logit-lens run"):
        build_run_features(tuned_run)


def test_greedy_run_builds_but_does_not_pair_with_scripted_answers(pilot_runs, tmp_path, tiny_lm):
    _, tuned_run = pilot_runs
    records, _ = scripted_records()
    run(pilot_config(tmp_path, "greedy"), tiny_lm, records, lens=LogitLens(tiny_lm.model), log=quiet)
    greedy_run = tmp_path / "greedy"
    answers = pd.read_parquet(greedy_run / "answers.parquet")
    table, meta = build_run_features(greedy_run)
    assert len(table) == len(answers) * len(VARIANTS)
    total = 0
    for row in meta["status_counts"]:
        total += row["records"]
    assert total == len(table)

    # real generation gives other tokens than the script, so the pair is refused
    with pytest.raises(ValueError, match="answers differ"):
        build_run_features(tuned_run, entropy_run_dir=greedy_run)


def test_pilot_commands_on_real_runs(pilot_runs, tmp_path):
    logit_run, tuned_run = pilot_runs
    report = tmp_path / "report"
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    commands = [
        ["scripts/build_features.py", "--run-dir", str(tuned_run), "--entropy-run-dir", str(logit_run)],
        ["scripts/pilot_report.py", "--run-dir", str(tuned_run), "--out-dir", str(report)],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=ROOT, env=environment, check=True,
                       capture_output=True)

    summary = json.loads((report / "pilot_summary.json").read_text())
    assert summary["answers"] == 2 * len(TEXTS)
    # lyon, rome, the empty answer and the article are wrong in each split
    assert summary["by_split"] == {"fit": {"answers": 6, "wrong": 4}, "val": {"answers": 6, "wrong": 4}}
    assert summary["one_record_per_answer"] is True
    assert summary["entropy_source"] == {"run_id": "p", "lens": "logit"}

    table = pd.read_parquet(tuned_run / "features.parquet")
    histogram = pd.read_csv(report / "d_histogram.csv")
    for variant, rows in histogram.groupby("variant"):
        usable = table[(table["variant"] == variant) & (table["status"] == "ok")]
        assert rows["correct"].sum() + rows["wrong"].sum() == len(usable)
    assert (report / "d_histogram.pdf").stat().st_size > 0

    # paris, lyon, paris and rome are ok under every variant in val
    aurocs = pd.read_csv(report / "pilot_auroc.csv")
    assert set(aurocs["variant"]) == set(VARIANTS)
    assert (aurocs["n_val"] == 4).all()

    cases = pd.read_csv(report / "pilot_cases.csv", dtype={"question_id": str})
    answers = pd.read_parquet(tuned_run / "answers.parquet").set_index("question_id")
    assert len(cases) == 8
    for _, case in cases.iterrows():
        assert case["question"] == answers.loc[case["question_id"], "question"]
