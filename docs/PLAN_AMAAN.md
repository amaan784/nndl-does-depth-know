# Amaan: features, baselines, detector and the held-out main table

Scope: from "one question has a grade and a cached layer trace" to the frozen detector and the held-out main table.
Adit hands over the cache (see [PLAN_ADIT.md](PLAN_ADIT.md)). Rahul starts from the frozen detector.

## Code layout

```
ddk/
  trajectory.py    # one token's trace from token_layers rows, and d, f, r
  features.py      # question-level records for the three token-position variants
  baselines.py     # final confidence, mean answer-token log prob, named feature sets
  feature_run.py   # run directory -> features.parquet + features_meta.json
  metrics.py       # auroc, risk-coverage, selective risk
  bootstrap.py     # paired bootstrap over question ids
  detector.py      # l2 logistic regression, split guard, validation selection
  scorer.py        # frozen_config.yaml, scoring new records
  pilot.py         # pilot gate: row counts, d histogram, first auroc table, cases to inspect
  semantic_entropy.py  # fixed test subset, meaning clusters, semantic entropy per question
  selection.py     # saved features -> feature_spec.yaml, validation_results.csv, frozen_config.yaml
  main_table.py    # held-out scores, paired intervals, risk-coverage, semantic-entropy subset
scripts/
  build_features.py
  score.py
  pilot_report.py
  pick_semantic_subset.py
  semantic_entropy.py
  select_detector.py
  main_table.py
```

## Feature definitions

For one answer token with layers 1..L read through the run's lens:

- **Trajectory**: `traj_01 .. traj_L`, the probability each layer gives the final layer's top token (`p_final_token`).
- **Final confidence**: `final_conf`, the last value of the trajectory. This is the standard confidence baseline.
- **d (convergence depth)**: the smallest layer l* such that the top token equals the final top token at every layer from l* to L, divided by L.
- **f (flips)**: the number of layer-to-layer changes of the top token. Not normalized.
- **r (patience)**: the longest run of consecutive layers with the same top token, divided by L. Any token counts, not only the final one.
- **TriLens readouts**: `ent_resid_*`, `ent_attn_*`, `ent_mlp_*`, kept as three separate families.

The plan's example `A A A A A A A B B C C C` gives d = 10/12, f = 2 and r = 7/12, and the tests check it.
Ties in probability cannot reach these features, because they compare the cached `top_token_id` values.
A single-layer trace gives d = 1, f = 0 and r = 1.

## Token-position variants

Every answer row becomes one record per variant:

| Variant | Tokens read |
|---|---|
| `first_content` | `first_content_token_idx` from the cache |
| `last_token` | `answer_token_end - 1` |
| `aggregate` | every answer token, features averaged element-wise |

For a single-token answer the three records are identical. Validation picks the variant.

## Denominators

A record that cannot be built keeps its row with a `status` and NaN features, so no question disappears silently.
Statuses: `ok`, `empty_answer`, `no_content_token` (first_content only), `missing_token_rows`, `missing_layers`, `duplicate_layers`, `non_finite`, `final_top_mismatch`.
`features_meta.json` stores the counts per variant and status, plus the source run, model revision, lens and cache schema version.

## Running

```bash
python scripts/build_features.py --run-dir <run_dir>              # writes into the run directory
python scripts/build_features.py --run-dir <run_dir> --out-dir X  # or somewhere else
```

Plan item 6 reads the trajectory (top tokens and `p_final_token`) through the tuned lens and all three TriLens entropies through the logit lens.
Adit's cache decodes the attention and MLP outputs with the logit lens in every run, but `entropy_resid` uses the run's lens.
So a tuned-lens run (`<run_id>_tuned`) is built together with its logit-lens run, which supplies `entropy_resid`:

```bash
python scripts/build_features.py --run-dir <run>_tuned --entropy-run-dir <run>
```

The build checks that both runs share the model, revision, precision, split, seed and layer count, and that every (question, sample) has the same generated tokens, answer span and grade.
A tuned-lens run without its logit-lens run is refused. `features_meta.json` records `entropy_lens` and `entropy_source`.

The mean answer-token log prob is recomputed from `token_logprobs` over the answer span and checked against `mean_answer_logprob` in the cache. A mismatch stops the build.

A pilot run labels every row `pilot`. The build looks up each question's real split (fit or val) from the pilot flags in `data/splits.csv` and records `split_source` in `features_meta.json`, so pilot records can go straight into fitting and validation.

## Pilot gate

On the 200-question pilot, per model:

```bash
python scripts/build_features.py --run-dir <pilot_run>
python scripts/pilot_report.py --run-dir <pilot_run> --out-dir <report_dir>
```

The report writes:

- `pilot_summary.json`: answers per split with wrong counts, records per variant, whether every variant has one record per answer, and status counts.
- `d_histogram.csv` and `d_histogram.pdf`: counts of each depth d = k / L for correct and wrong answers, one panel per variant, records with status `ok` only. The figure shows the share within each class and the legend gives each class's N.
- `pilot_auroc.csv`: every candidate fitted on the pilot's fit questions and scored on its val questions, plus the unfitted confidence and log prob baselines on the same validation answers.
- `pilot_cases.csv`: the most confident wrong answers and the latest-settling correct answers, with the question and extracted answer, to inspect with Adit.

About half the pilot questions are fit and half are val, so the AUROC table is a sanity check and selects nothing. A weak pilot result is still a valid result.

## Semantic entropy

Plan item 5, the expensive baseline, on 500 Qwen test questions.

- `data/semantic_subset.csv` fixes the 500 question IDs. `scripts/pick_semantic_subset.py` drew them once from the test split with seed 0, from split labels alone, before any detector was frozen. Redrawing needs `--force`.
- Adit's sampling mode (10 answers per question at temperature 1.0) runs on those IDs. The runner cannot take an ID list yet, so that option is still needed.
- Answers are clustered greedily: an answer joins the first cluster whose first member shares its meaning. Two answers share a meaning when their normalized text is equal, or when each entails the other with the question in front of each answer, judged by `microsoft/deberta-large-mnli` as in Kuhn et al. (2023). Empty answers form their own meaning.
- For cluster shares p, semantic entropy is minus the sum of p log p with the natural log. Ten answers in one cluster give 0, and ten different meanings give log 10.

```bash
python scripts/semantic_entropy.py --run-dir <sampled_run> --out-dir <dir>
```

The command refuses a run that was not sampled at temperature 1.0 with 10 answers per question, a run on another split, and any subset question without all 10 samples.
`semantic_entropy_meta.json` records the run, the subset file hash and seed, the NLI model with the hub commit actually loaded, and the meaning rule.

## Metrics

The wrong answer is the positive class everywhere, and every score is an error risk, so larger means more likely wrong.

- **AUROC** (`ddk/metrics.py`): the chance a random wrong answer outranks a random correct one, with ties counted half. A set holding one class returns NaN, never 0.5.
- **Risk-coverage**: accept the lowest-risk answers first. Selective risk is the fraction wrong among accepted answers. Tied scores are accepted together.
- **Paired bootstrap** (`ddk/bootstrap.py`): resample question IDs and apply each draw to every method, so differences are paired. A draw with one class is skipped for every method and counted. The seed, replicate count and skip count are saved with the result.

The plan's scorer example (risks 0.10, 0.20, 0.80 for correct, wrong, correct) gives coverage 1/3, 2/3, 1 with risk 0, 1/2, 1/3 and AUROC 0.50, and the tests check it.

## Detector and selection

- `ddk/detector.py` fits an L2 logistic regression with Newton steps on log loss plus `l2 / 2` times the squared weights. The bias is not penalized. This is the same objective as scikit-learn with `C = 1 / l2`, and a test checks the coefficients agree.
- Scaling is learned from the fit records only. A constant column is left unscaled.
- Fitting refuses any record whose split is not `fit`, and the validation comparison refuses any record whose split is not `val`. Test IDs cannot reach a fit or a selection.
- Candidates are every (variant, feature set) pair from `candidate_feature_sets`, plus d, f and r added to each variant's best published readout. All candidates are scored on the answers that are `ok` under every variant, so they share one denominator.
- Selection rule, recorded before selecting and saved with the result: highest validation AUROC, ties within 1e-9 go to fewer feature columns, then variant name, then feature set name.

## Freeze and score

`ddk/scorer.py` writes `frozen_config.yaml` with the model and lens it belongs to, the variant, the ordered columns, scaling, coefficients, label column, positive class, selection rule, seed and the full validation table. Freezing refuses fit and val features from different models or lenses.

```bash
python scripts/select_detector.py --fit-dir <fit_features> --val-dir <val_features> --out-dir <frozen_dir> --seed 0
```

This writes `feature_spec.yaml` before the comparison runs, then `validation_results.csv` and `frozen_config.yaml`.
The frozen file also keeps every other detector fitted for the selected variant under `prespecified`, so the held-out table reports them without refitting, and the metric settings: 1000 bootstrap replicates, 95% percentile intervals, final confidence as the reference.

```bash
python scripts/score.py --frozen frozen_config.yaml --features-dir <run_dir> --out heldout_scores.parquet
```

Scoring refuses features from another model revision, lens or layer count. Records that are not `ok` keep their status and get no risk.

## Held-out main table

Run once per model pair after both freezes, on the test features:

```bash
python scripts/main_table.py --out-dir <dir> \
    --run qwen <qwen_frozen_config.yaml> <qwen_test_features> \
    --run smollm2 <smollm2_frozen_config.yaml> <smollm2_test_features> \
    --semantic qwen <semantic_entropy.parquet>
```

- Only test records are read, and only those with status `ok` under the frozen variant are scored. Excluded records are counted per status in `main_table_meta.json`.
- Methods: unfitted final confidence (the reference), unfitted mean log prob, every prespecified detector except the one-column confidence and log prob fits (they only rescale the baselines), and the selected detector.
- Each row of `main_table.csv` gives N, the number wrong, AUROC with its paired percentile interval, the gap to final confidence with its paired interval, and AURC. The bootstrap uses the frozen seed and replicate count.
- The semantic-entropy rows use only subset questions that are `ok` under the frozen variant, with final confidence, the selected detector and semantic entropy all on those same questions.
- `risk_coverage.pdf` plots selective risk against coverage for final confidence and the selected detector, one panel per model with its N. `heldout_scores.parquet` keeps every method's risk per question.
