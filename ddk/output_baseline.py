"""a baseline from the last layer and the generated answer, against the frozen depth detector

this comparison was added after the held-out results were seen, so it is exploratory. every
detector is fitted on the fit split and held-out questions are only ever scored
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ddk.baselines import LOGPROB_COLUMN, baseline_risk, candidate_feature_sets
from ddk.detector import DEFAULT_L2, common_ok_ids, fit_detector, restrict_to_keys
from ddk.features import ANSWER_KEY, LABEL_COLUMNS, VARIANTS
from ddk.main_table import _jsonable, check_semantic_model, evaluate_methods, heldout_scores, semantic_subset_scores
from ddk.metrics import auroc
from ddk.precision_eval import PRECISIONS, check_run, check_same_setup, compare_precisions, full_set_aurocs
from ddk.run import git_state, sha256_file
from ddk.scorer import FrozenDetector, check_features_match, load_frozen, score_records
from ddk.selection import load_features
from ddk.transfer import interval

REFERENCE = "output"
DETECTOR = "selected"
STATUS = "exploratory, designed after the held-out results were seen"
# fixed is the detector's own l2, validation lets every feature set pick its own
L2_RULES = ("fixed", "validation")
L2_GRID = (1.0, 10.0, 100.0, 1000.0)
# one lens, tokenizer and cache layout, or the features do not mean the same thing
SOURCE_FIELDS = ("model_name", "model_revision", "tokenizer_revision", "lens", "lens_sha256", "cache_schema_version")
KEPT_METHODS = ("confidence", "logprob", "selected")
FEATURE_FILES = ("features.parquet", "features_meta.json")
REFIT_TOLERANCE = 1e-6
SAME_LENGTH_METHODS = ("confidence", "logprob", "selected", "output")
# longer answers are rare, so they share one row
LONGEST_ROW = 8


def method_sets(num_layers: int) -> dict[str, list[str]]:
    """the output baseline, two smaller versions, three with layer features added, two without the last layer"""
    families = candidate_feature_sets(num_layers)
    entropies = families["entropy_resid"]
    no_length = [entropies[-1], "final_conf", LOGPROB_COLUMN]
    output = [*no_length, "n_tokens"]
    earlier = entropies[:-1]
    scalars = families["scalars"]
    rest = families["trajectory"] + families["entropy_attn"] + families["entropy_mlp"]
    earlier_layers = earlier + scalars
    for family in ("trajectory", "entropy_attn", "entropy_mlp"):
        earlier_layers = earlier_layers + families[family][:-1]
    return {
        REFERENCE: output,
        "output_no_length": no_length,
        "confidence_and_length": ["final_conf", "n_tokens"],
        "output_plus_entropy": output + earlier,
        "output_plus_scalars": output + scalars,
        "output_plus_all_layers": output + earlier + scalars + rest,
        "earlier_entropy": earlier,
        "earlier_layers": earlier_layers,
    }


def check_source(frozen: FrozenDetector, part: str, meta: dict, fields: tuple = SOURCE_FIELDS) -> None:
    """one feature folder must share the fit run's model, tokenizer, lens file and cache layout"""
    check_features_match(frozen, meta)
    for name in fields:
        expected = frozen.fit_source.get(name)
        found = meta["source"].get(name)
        if expected is None or found != expected:
            raise ValueError(f"{part} features have {name} {found!r}, the detector's fit run has {expected!r}")


def check_sources(frozen: FrozenDetector, metas: dict) -> None:
    """every part must match the fit run, and fit and val must be the runs the detector used"""
    for part, meta in metas.items():
        check_source(frozen, part, meta)
    for part, run_id in (("fit", frozen.fit_run), ("val", frozen.val_run)):
        if metas[part]["source"]["run_id"] != run_id:
            raise ValueError(f"the detector used {part} run {run_id}, got {metas[part]['source']['run_id']}")


def check_refit(frozen: FrozenDetector, fit_rows: pd.DataFrame) -> None:
    """refitting the frozen detector on these rows must give it back, so both use the same answers"""
    again = fit_detector(fit_rows, frozen.detector.columns, frozen.label, frozen.detector.l2)
    for name in ("mean", "scale", "weights", "bias"):
        old = getattr(frozen.detector, name)
        if not np.allclose(getattr(again, name), old, rtol=0, atol=REFIT_TOLERANCE):
            raise ValueError(f"refitting on these fit records changes the frozen detector's {name}")


def fit_methods(fit_rows: pd.DataFrame, val_rows: pd.DataFrame, num_layers: int, label: str, rule: str) -> dict:
    """one detector per feature set, with the l2 fixed or picked by validation auroc"""
    if rule not in L2_RULES:
        raise ValueError(f"unknown l2 rule {rule!r}, expected one of {L2_RULES}")
    choices = (DEFAULT_L2,) if rule == "fixed" else L2_GRID
    detectors = {}
    for name, columns in method_sets(num_layers).items():
        best_score = -math.inf
        for l2 in choices:
            detector = fit_detector(fit_rows, columns, label, l2)
            score = auroc(detector.risk(val_rows), val_rows[label].to_numpy())
            # a tie keeps the smaller l2, which comes first
            if score > best_score:
                best_score = score
                detectors[name] = detector
        if name not in detectors:
            raise ValueError("validation needs both correct and wrong answers")
    return detectors


def same_length_auroc(risk, correct, lengths) -> float:
    """auroc over pairs of answers with equally many tokens, where length itself cannot help"""
    risk = np.asarray(risk, dtype=float)
    correct = np.asarray(correct)
    if not np.isfinite(risk).all() or not np.isin(correct, (0, 1)).all():
        raise ValueError("risk scores must be finite and labels 0 or 1")
    wrong = correct == 0
    groups = np.unique(np.asarray(lengths), return_inverse=True)[1]
    ranks = pd.Series(risk).groupby(groups).rank(method="average").to_numpy()
    num_wrong = np.bincount(groups, weights=wrong)
    num_right = np.bincount(groups) - num_wrong
    pairs = float((num_wrong * num_right).sum())
    if pairs == 0:
        return math.nan
    # mann-whitney u summed over the lengths, from ranks taken within each length
    wins = ranks[wrong].sum() - (num_wrong * (num_wrong + 1) / 2).sum()
    return float(wins / pairs)


def compare_same_length(scores: pd.DataFrame, lengths, label: str, seed: int, replicates: int,
                        confidence: float) -> pd.DataFrame:
    """same-length auroc and its paired gap to final confidence, on the main table's draws"""
    correct = scores[label].to_numpy()
    lengths = np.asarray(lengths)
    points = {}
    draws = {}
    for method in SAME_LENGTH_METHODS:
        points[method] = same_length_auroc(scores[method], correct, lengths)
        draws[method] = np.full(replicates, np.nan)
    rng = np.random.default_rng(seed)
    for number in range(replicates):
        sample = rng.integers(0, len(correct), size=len(correct))
        for method in SAME_LENGTH_METHODS:
            risk = scores[method].to_numpy()
            draws[method][number] = same_length_auroc(risk[sample], correct[sample], lengths[sample])
    rows = []
    for method in SAME_LENGTH_METHODS:
        low, high = interval(draws[method], confidence)
        row = {"method": method, "n": len(scores), "auroc": points[method], "auroc_low": low, "auroc_high": high,
               "gap_to_confidence": math.nan, "gap_low": math.nan, "gap_high": math.nan}
        if method != "confidence":
            row["gap_to_confidence"] = points[method] - points["confidence"]
            row["gap_low"], row["gap_high"] = interval(draws[method] - draws["confidence"], confidence)
        rows.append(row)
    return pd.DataFrame(rows)


def answers_by_length(rows: pd.DataFrame) -> pd.DataFrame:
    """mean final confidence and the share right for every answer length"""
    results = []
    for length, group in rows.groupby(rows["n_tokens"].clip(upper=LONGEST_ROW)):
        row = {"tokens": f"{length}+" if length == LONGEST_ROW else str(length), "n": len(group),
               "mean_confidence": float(group["final_conf"].mean())}
        for label in LABEL_COLUMNS:
            row[f"share_{label}"] = float(group[label].mean())
        results.append(row)
    return pd.DataFrame(results)


def compare_methods(scores: pd.DataFrame, label: str, seed: int, replicates: int, confidence: float) -> pd.DataFrame:
    """auroc per method with its paired gap to final confidence, the frozen detector and the output baseline"""
    table = None
    for reference, name in (("confidence", "confidence"), (DETECTOR, "detector"), (REFERENCE, "output")):
        against, _ = evaluate_methods(scores, label, seed, replicates, confidence, reference)
        if table is None:
            table = against.drop(columns=["kind", "gap_to_reference", "gap_low", "gap_high"])
        table[f"gap_to_{name}"] = against["gap_to_reference"]
        table[f"{name}_gap_low"] = against["gap_low"]
        table[f"{name}_gap_high"] = against["gap_high"]
    return table


def base_scores(frozen: FrozenDetector, rows: pd.DataFrame) -> pd.DataFrame:
    """the two unfitted baselines and the frozen detector on validation rows"""
    scores = rows[[*ANSWER_KEY, *LABEL_COLUMNS]].copy()
    for name in ("confidence", "logprob"):
        scores[name] = baseline_risk(rows, name).to_numpy()
    scores["selected"] = frozen.detector.risk(rows)
    return scores


def compare_model(frozen: FrozenDetector, tables: dict, metas: dict, question_files: dict,
                  semantic: pd.DataFrame | None, replicates: int) -> dict:
    """every method on validation and on each held-out set, for both l2 rules and both labels

    tables and metas hold fit, val and one entry per held-out set named in question_files
    """
    interval_level = frozen.metrics["bootstrap_confidence"]
    check_sources(frozen, metas)
    fit_rows = restrict_to_keys(tables["fit"], frozen.variant, common_ok_ids(tables["fit"], VARIANTS))
    val_rows = restrict_to_keys(tables["val"], frozen.variant, common_ok_ids(tables["val"], VARIANTS))
    check_refit(frozen, fit_rows)
    if set(fit_rows["question_id"]) & set(val_rows["question_id"]):
        raise ValueError("the fit and validation records share questions")

    sets = {"validation": (base_scores(frozen, val_rows), val_rows)}
    counts = {"fit": len(fit_rows), "validation": len(val_rows)}
    for name, path in question_files.items():
        scores, counts[name] = heldout_scores(frozen, tables[name], metas[name], path)
        if counts[name]["missing"] or counts[name]["excluded"]:
            raise ValueError(f"{name} does not cover every question: {counts[name]}")
        rows = tables[name][tables[name]["variant"] == frozen.variant].reset_index(drop=True)
        sets[name] = (scores[[*ANSWER_KEY, *LABEL_COLUMNS, *KEPT_METHODS]], rows)

    results = []
    same_length = []
    by_length = []
    for name in question_files:
        by_length.append(answers_by_length(sets[name][1]).assign(evaluated_on=name))
    fitted = {}
    for rule in L2_RULES:
        fitted[rule] = fit_methods(fit_rows, val_rows, frozen.num_layers, frozen.label, rule)
        scored = {}
        for name, (scores, rows) in sets.items():
            scores = scores.copy()
            for method, detector in fitted[rule].items():
                scores[method] = detector.risk(rows)
            scored[name] = (scores, rows)
        if semantic is not None:
            check_semantic_model(semantic, frozen)
            scores, rows = scored["held-out"]
            subset, _ = semantic_subset_scores(scores, semantic, rows)
            scored["semantic-entropy subset"] = (subset, rows)
        for name, (scores, rows) in scored.items():
            for label in LABEL_COLUMNS:
                table = compare_methods(scores, label, frozen.seed, replicates, interval_level)
                for column, value in (("label", label), ("l2_rule", rule), ("evaluated_on", name)):
                    table.insert(0, column, value)
                results.append(table)
                if rule == "fixed" and name in question_files:
                    table = compare_same_length(scores, rows["n_tokens"], label, frozen.seed, replicates,
                                                interval_level)
                    table.insert(0, "label", label)
                    table.insert(0, "evaluated_on", name)
                    same_length.append(table)
    tables = {"output_baseline": results, "same_length": same_length, "by_length": by_length}
    for name, parts in tables.items():
        tables[name] = pd.concat(parts, ignore_index=True)
    return {"tables": tables, "detectors": fitted, "counts": counts}


def compare_precision(frozen: FrozenDetector, detector, folders: dict, replicates: int) -> pd.DataFrame:
    """the output baseline and the frozen detector on fp16, int8 and int4, matched and on all questions"""
    manifests = {}
    answers = {}
    risks = {"output": {}, "selected": {}}
    for precision in PRECISIONS:
        output_dir, features_dir = folders[precision]
        manifests[precision] = json.loads((Path(output_dir) / "manifest.json").read_text())
        table, meta = load_features(features_dir)
        check_run(manifests[precision], meta, Path(output_dir).name, precision)
        # the same TriviaQA questions too, unlike the natural questions folder
        check_source(frozen, precision, meta, (*SOURCE_FIELDS, "dataset_revision"))
        answers[precision] = pd.read_parquet(Path(output_dir) / "answers.parquet")
        scores = score_records(frozen, table, meta)
        if not (scores["status"] == "ok").all() or not (scores["split"] == "test").all():
            raise ValueError(f"{precision} must hold test records with status ok only")
        rows = table[table["variant"] == frozen.variant].reset_index(drop=True)
        risks["selected"][precision] = scores
        risks["output"][precision] = scores.assign(risk=detector.risk(rows))
    check_same_setup(manifests)

    matched_ids = compare_precisions(answers)[2]["matched_ids"]
    results = []
    for method, scores in risks.items():
        matched = {}
        for precision in PRECISIONS:
            keep = scores[precision]["question_id"].isin(matched_ids)
            matched[precision] = scores[precision][keep]
        for name, rows in (("matched", matched), ("all", scores)):
            table = full_set_aurocs(rows, frozen.seed, replicates, frozen.metrics["bootstrap_confidence"])
            table.insert(1, "n", len(rows["fp16"]))
            table.insert(0, "questions", name)
            table.insert(0, "method", method)
            results.append(table)
    return pd.concat(results, ignore_index=True)


def describe_runs(frozen: FrozenDetector, metas: dict) -> dict:
    """the setup all feature folders share, and what tells each run apart"""
    setup = {}
    for name in SOURCE_FIELDS:
        setup[name] = frozen.fit_source[name]
    runs = {}
    for part, meta in metas.items():
        runs[part] = {}
        for name in ("run_id", "precision", "seed", "dataset_revision", "splits_file_sha256"):
            runs[part][name] = meta["source"].get(name)
    return {"setup": setup, "runs": runs}


def hash_files(folder: str | Path, names: tuple) -> dict:
    """sha256 of files in a run's folder, keyed by the last part of the path"""
    hashes = {}
    for name in names:
        hashes[f"{Path(folder).parent.name}/{Path(folder).name}/{name}"] = sha256_file(Path(folder) / name)
    return hashes


def write_output_baseline(models: dict, question_files: dict, out_dir: str | Path,
                          replicates: int | None = None) -> dict[str, pd.DataFrame]:
    """write output_baseline, same_length, by_length and output_precision csv files and one meta json

    models maps a name to its frozen file, a features folder per part, and optionally a semantic
    entropy parquet and the (outputs, features) folders of each precision
    """
    tables = {"output_baseline": [], "same_length": [], "by_length": [], "output_precision": []}
    details = {}
    for model, files in models.items():
        frozen = load_frozen(files["frozen"])
        draws = frozen.metrics["bootstrap_replicates"] if replicates is None else replicates
        parts = {}
        metas = {}
        read = {"frozen_config.yaml": sha256_file(files["frozen"])}
        for part, folder in files["features"].items():
            parts[part], metas[part] = load_features(folder)
            read.update(hash_files(folder, FEATURE_FILES))
        semantic = None
        if files.get("semantic"):
            semantic = pd.read_parquet(files["semantic"])
            read["semantic_entropy.parquet"] = sha256_file(files["semantic"])
        result = compare_model(frozen, parts, metas, question_files, semantic, draws)
        fitted = result["detectors"]
        for name, table in result["tables"].items():
            tables[name].append(table.assign(model=model))
        if files.get("precision"):
            rows = compare_precision(frozen, fitted["fixed"][REFERENCE], files["precision"], draws)
            tables["output_precision"].append(rows.assign(model=model))
            for output_dir, features_dir in files["precision"].values():
                read.update(hash_files(output_dir, ("manifest.json", "answers.parquet")))
                read.update(hash_files(features_dir, FEATURE_FILES))
        chosen = {}
        for method, detector in fitted["validation"].items():
            chosen[method] = detector.l2
        details[model] = {
            "variant": frozen.variant, "selected_feature_set": frozen.feature_set, "label": frozen.label,
            **describe_runs(frozen, metas), "counts": result["counts"], "validation_l2": chosen,
            "output_detector": asdict(fitted["fixed"][REFERENCE]),
            "bootstrap": {"seed": frozen.seed, "replicates": draws,
                          "confidence": frozen.metrics["bootstrap_confidence"]},
            "source_file_sha256": read,
        }

    questions = {}
    for name, path in question_files.items():
        questions[name] = {"file": Path(path).name, "sha256": sha256_file(path)}
    meta = {
        "status": STATUS, "output_baseline": REFERENCE, "depth_detector": DETECTOR, "models": details,
        "question_files": questions,
        "l2_rules": {"fixed": DEFAULT_L2, "validation": L2_GRID}, "numpy_version": np.__version__,
        "pandas_version": pd.__version__, **git_state(),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, parts in tables.items():
        if not parts:
            continue
        written[name] = pd.concat(parts, ignore_index=True)
        # the model names every row, so it comes first
        for column in ("evaluated_on", "model"):
            if column in written[name]:
                written[name].insert(0, column, written[name].pop(column))
        written[name].to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    text = json.dumps(_jsonable(meta), indent=2, allow_nan=False) + "\n"
    (out / "output_baseline_meta.json").write_text(text, encoding="utf-8", newline="\n")
    return written
