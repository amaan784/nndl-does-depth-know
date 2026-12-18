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
  output_baseline.py   # a baseline from the last layer and the answer length, against the frozen detector
scripts/
  build_features.py
  score.py
  pilot_report.py
  pick_semantic_subset.py
  semantic_entropy.py
  select_detector.py
  main_table.py
  output_baseline.py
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
`features_meta.json` stores the counts per variant and status, plus the source run, model and tokenizer revision, precision, seed, lens, cache schema version, dataset revision, splits file hash and, for a tuned lens, the checkpoint's sha256. Fields the manifest leaves empty are listed under `missing_source_fields`.
The build refuses rows whose run ID or lens differs from the manifest.
`mean_logprob` is filled for every non-empty answer, so the log prob baseline is scored only on records with status `ok`, the same answers as every other feature set.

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
This changed what `ent_resid_*` means for a tuned run, so the feature schema is now 2 and a detector frozen on schema 1 features refuses them.
Adit's `scripts/check_handoff.py` also checks each logit and tuned pair (device, batch size, attention and MLP entropies), so run it on the Drive outputs first.

The mean answer-token log prob is recomputed from `token_logprobs` over the answer span and checked against `mean_answer_logprob` in the cache. A mismatch stops the build.

A pilot run labels every row `pilot`. The build looks up each question's real split (fit or val) from the pilot flags in `data/splits.csv`, after checking the file's hash against the run's, and records `split_source` in `features_meta.json`.
Pilot records feed the pilot gate. They are not mixed with the full fit and val runs, which already hold the same questions.

### Tests on real runner output

Most feature tests write their caches by hand. `tests/test_runner_to_features.py` instead runs Adit's runner on the tiny Llama and Qwen2 models from `tests/conftest.py` and builds features from what it writes:

- A scripted pilot run on six fit and six val pilot questions gives right, wrong, empty and article-only answers. Each answer gets one record per variant with the status its text calls for.
- One wrong answer is `Answer: The Lyon.`, so its first content token is not the first answer token and its span ends before the last generated token. A variant that reads the wrong token then fails.
- Every `ok` record matches the cached layer trace read through `ddk.handoff.trajectory`: trajectory, final confidence, all three entropies, and d, f and r recomputed from the top tokens. The tokens each variant reads come from the answer row, not from the feature table.
- A tuned-lens run uses a lens that is saved and loaded back, the way `scripts/cache.py` reads one. Its features take all three entropies from the logit-lens run. Its final confidence matches the logit run, because the last layer is never translated. Its trajectory, d, f and r match its own trace. `lens_sha256` matches the saved translators.
- A tuned run alone is refused. A greedy run from real generation matches its own trace too, but it cannot be the scripted tuned run's entropy source, because its answers differ.
- `scripts/build_features.py` and `scripts/pilot_report.py` run as commands on the tuned pair and give the expected counts.

The runs are made once per model for the whole module. The scripted generator lives in `tests/runner_fixtures.py`, shared with `tests/test_handoff.py`.
These tests need the pinned `transformers` and `jinja2` from `requirements.txt`.

## Pilot gate

On the 200-question pilot, per model:

```bash
# logit lens only
python scripts/build_features.py --run-dir <pilot_run>
python scripts/pilot_report.py --run-dir <pilot_run> --out-dir <report_dir>

# tuned lens, the plan's main path, with entropies from the logit-lens run
python scripts/build_features.py --run-dir <pilot_run>_tuned --entropy-run-dir <pilot_run>
python scripts/pilot_report.py --run-dir <pilot_run>_tuned --out-dir <report_dir>
```

The report refuses features that are not from a pilot run or hold any record outside fit and val, before writing anything.

The report writes:

- `pilot_summary.json`: answers per split with wrong counts, records per variant, whether every variant has one record per answer, and status counts.
- `d_histogram.csv` and `d_histogram.pdf`: counts of each depth d = k / L for correct and wrong answers, one panel each for `first_content` and `last_token`, records with status `ok` only. The aggregate variant's d is a mean over tokens, not a whole number of layers, so it has no panel. The figure shows the share within each class and the legend gives each class's N.
- `pilot_auroc.csv`: every candidate fitted on the pilot's fit questions and scored on its val questions, plus the unfitted confidence and log prob baselines on the same validation answers.
- `pilot_cases.csv`: the most confident wrong answers and the latest-settling correct answers, with the question and extracted answer, to inspect with Adit. The text is joined on question and sample, so a tuned run's features pick up the text from either run, and a case with no answer row stops the report.

About half the pilot questions are fit and half are val, so the AUROC table is a sanity check and selects nothing. A weak pilot result is still a valid result.

## Semantic entropy

Plan item 5, the expensive baseline, on 500 Qwen test questions.

- `data/semantic_subset.csv` fixes the 500 question IDs: the first 500 test questions in `data/splits.csv` order. Adit's split script shuffled the test questions with a fixed seed, so they are a random sample, chosen from split labels alone before any detector was frozen. Redrawing needs `--force`.
- After the freeze, Adit's sampling mode (10 answers per question at temperature 1.0) runs on them with a `qwen_sample10_test` config, the `qwen_sample10_val` config with `split: test` and run ID `qwen25-1.5b_sample10_test`. `--limit 500` takes exactly the subset, and Adit's handoff check accepts a run that covers the first N questions of its split. Semantic entropy needs no cache:

  ```bash
  python scripts/run.py --config configs/qwen_sample10_test.yaml --limit 500 --no-cache
  ```

- Answers are clustered greedily: an answer joins the first cluster whose first member shares its meaning. Two answers share a meaning when their normalized text is equal with punctuation both dropped and turned into spaces, so 1.5 and 15 differ, or when each entails the other with the question in front of each answer, judged by `microsoft/deberta-large-mnli`. This follows the bidirectional entailment rule described by Kuhn et al. (2023). Blank answers form their own meaning. The `extracted_answer` column is clustered, not the raw output.
- For cluster shares p, semantic entropy is minus the sum of p log p with the natural log. Ten answers in one cluster give 0, and ten different meanings give log 10.

```bash
python scripts/semantic_entropy.py --run-dir <sampled_run> --out-dir <dir>
```

The command refuses a run from any model but Qwen2.5-1.5B-Instruct, a run that was not sampled at temperature 1.0 with 10 answers per question, a run on another split, and any subset question without all 10 samples.
Each row of `semantic_entropy.parquet` names the run, model and revision. `semantic_entropy_meta.json` records the run's seed, precision, split, decoding, dataset revision, splits file hash and grader version, the hash of its answers file, the subset file hash and rule, the NLI model with the hub commit both loads were pinned to, the NLI device and library versions, and the meaning rule.

## Metrics

The wrong answer is the positive class everywhere, and every score is an error risk, so larger means more likely wrong.

- **AUROC** (`ddk/metrics.py`): the chance a random wrong answer outranks a random correct one, with ties counted half. A set holding one class returns NaN, never 0.5.
- **Risk-coverage**: accept the lowest-risk answers first. Selective risk is the fraction wrong among accepted answers. Tied scores are accepted together.
- **Paired bootstrap** (`ddk/bootstrap.py`): resample question IDs and apply each draw to every method, so differences are paired. A draw with one class is skipped for every method and counted. The seed, replicate count and skip count are saved with the result.

The plan's scorer example (risks 0.10, 0.20, 0.80 for correct, wrong, correct) gives coverage 1/3, 2/3, 1 with risk 0, 1/2, 1/3 and AUROC 0.50, and the tests check it.

## Detector and selection

- `ddk/detector.py` fits an L2 logistic regression with Newton steps on log loss plus `l2 / 2` times the squared weights. The bias is not penalized. This is the same objective as scikit-learn with `C = 1 / l2`. A test checks the penalized gradient is zero at the returned weights, and another compares the coefficients with scikit-learn when it is installed.
- Scaling is learned from the fit records only. A constant column is left unscaled.
- Fitting refuses any record whose split is not `fit`, and the validation comparison refuses any record whose split is not `val`. Test IDs cannot reach a fit or a selection.
- Fitting and validation also refuse a question that appears twice within a variant, for example pilot records next to the full run or a sampled run.
- Candidates are every (variant, feature set) pair from `candidate_feature_sets`, plus d, f and r added to each variant's best published readout. All candidates are scored on the answers that are `ok` under every variant, so they share one denominator.
- Selection rule, recorded before selecting and saved with the result: highest validation AUROC, ties within 1e-9 go to fewer feature columns, then variant name, then feature set name.

## Freeze and score

`ddk/scorer.py` writes `frozen_config.yaml` with the model and lens it belongs to, the feature schema version, the variant, the ordered columns, scaling, coefficients, label column, positive class, the selection rule that was applied, the full validation table, and the fit and val runs' source fields (run ID, seed, precision, revisions, cache schema). `seed` is the held-out bootstrap seed, since fitting is deterministic. The frozen schema is 2: it adds the prespecified detectors, the metric settings, the feature schema and both runs' source fields.
Freezing refuses fit and val features from different models, lenses or feature schemas, a selection that is not the rule's winner, and a detector whose columns do not match the selected set.

```bash
python scripts/select_detector.py --fit-dir <fit_features> --val-dir <val_features> --out-dir <frozen_dir> --seed 0
```

This writes `feature_spec.yaml` before the comparison runs, then `validation_results.csv` and `frozen_config.yaml`.
The frozen file also keeps every other detector fitted for the selected variant under `prespecified`, so the held-out table reports them without refitting, and the metric settings: 1000 bootstrap replicates, 95% percentile intervals, final confidence as the reference.

```bash
python scripts/score.py --frozen frozen_config.yaml --features-dir <run_dir> --out heldout_scores.parquet
```

Scoring refuses features from another model revision, lens, layer count or feature schema. Records that are not `ok` keep their status and get no risk.
Validation scored every candidate on answers that are `ok` under every variant. Held-out scoring keeps every `ok` record of the frozen variant, so its N can be larger than the validation N.

## Held-out main table

Run once per model pair after both freezes, on the test features:

```bash
python scripts/main_table.py --out-dir <dir> \
    --run qwen <qwen_frozen_config.yaml> <qwen_test_features> \
    --run smollm2 <smollm2_frozen_config.yaml> <smollm2_test_features> \
    --semantic qwen <semantic_entropy.parquet>
```

- Only test records are read, one per question, and only those with status `ok` under the frozen variant are scored. Every record must be a test question in `--splits` (default `data/splits.csv`). `main_table_meta.json` counts the test questions in that file, the records evaluated, the records excluded per status and the test questions with no record, so a `--limit` run shows how much of the split it covers.
- Test features must have the precision the detector was fitted on. Quantized runs go through `scripts/score.py` for the precision study, not into this table.
- Methods: unfitted final confidence (the reference), unfitted mean log prob, every prespecified detector except the one-column confidence and log prob fits (they only rescale the baselines), and the selected detector. The selected set appears once, as `selected`.
- Each row of `main_table.csv` gives N, the number wrong, AUROC with its paired percentile interval, the gap to final confidence with its paired interval, and AURC. The bootstrap uses the frozen seed and replicate count.
- The semantic-entropy rows score every method above plus semantic entropy on the same subset questions, those that are `ok` under the frozen variant. The semantic entropy must come from the model and revision the detector was frozen for. Subset questions left out are counted by reason.
- The meta file also records each model's frozen config path and hash, the test features' source fields, the semantic entropy file's hash and meta, the splits file hash and the git commit.
- `risk_coverage.pdf` plots selective risk against coverage for final confidence and the selected detector, one panel per model with its N. Each step is drawn up to the coverage its tie group reaches. `heldout_scores.parquet` keeps every method's risk per question.
- Rerunning on the same files gives the same N, AUROC, gaps and AURC, and the same interval ends on the same NumPy version, since the seed and the draws are frozen.

## Output baseline

The main table compares the detector with one simple signal at a time. This check compares it with several at once, none of which needs the earlier layers.
**It was designed after the held-out results were seen, so it is exploratory, and the paper must say so.** The frozen detectors and the main table are unchanged.

```bash
python scripts/output_baseline.py --outputs-root /path/to/ddk-outputs --out-dir results/output_baseline
```

It reads saved features only, so it needs no model and no GPU. Every detector is the same L2 logistic regression as the frozen one, fitted on the same fit answers, and the held-out questions are only scored.

| Method | Columns |
|---|---|
| `output` | last-layer entropy, final confidence, answer log probability, number of answer tokens |
| `output_no_length` | `output` without the number of tokens |
| `confidence_and_length` | final confidence and the number of tokens |
| `output_plus_entropy` | `output` and the residual entropy of every earlier layer |
| `output_plus_scalars` | `output` and d, f and r |
| `output_plus_all_layers` | `output` and every layer feature |
| `earlier_entropy` | the residual entropy of every layer but the last |
| `earlier_layers` | every layer feature of every layer but the last, and d, f and r |

- `output_baseline.csv`: AUROC and the paired gaps to final confidence, to the frozen detector (`selected`) and to `output` on validation, TriviaQA test, Natural Questions and the semantic-entropy subset, for the strict and the lenient label. With `l2_rule` `fixed` the L2 is 1.0, as for the frozen detector. With `validation` each feature set takes the best of 1, 10, 100 and 1000 on validation, so its validation rows are optimistic.
- `same_length.csv`: AUROC over pairs of answers with the same number of tokens, and the gap to final confidence. There the length cannot help any method. The `output` baseline is clearly ahead of final confidence there only for Qwen on TriviaQA, and clearly behind it for Qwen on Natural Questions (strict label).
- `by_length.csv`: mean final confidence and the share right for each answer length. In the paper, `\QwenLenShortN`, `\QwenLenShortAcc` and `\QwenLenShortConf` are the count, share right and mean final confidence of Qwen's one-token TriviaQA test answers, and `\QwenLenLongN`, `\QwenLenLongAcc` and `\QwenLenLongConf` the same for its answers of `\LenLongTokens` (4) or more tokens, pooled by count. The final confidence here is averaged over the answer tokens, the position both detectors use.
- `output_precision.csv`: the `output` baseline and the frozen detector on fp16, 8-bit and 4-bit Qwen.
- `output_baseline_meta.json`: the fitted `output` detectors, the chosen L2 values, the model, tokenizer, dataset and lens of every run, and the hash of every file that was read.

Two rows put the rest in context. The frozen detectors also read the last layer's entropy, so `earlier_layers` is the one that shows what the earlier layers know without it. Read `output_no_length` beside `output` too. Without the number of tokens the baseline is not ahead of the detector in any of the four held-out cases, and for Qwen on Natural Questions it is clearly behind.

The script refuses features from another model, tokenizer, lens file or cache schema, a question without a record, and fit answers that do not give the frozen detector back when it is refitted. `paper_numbers.py` refuses the tables when their detector rows differ from the main table, the transfer table or the precision table, or when a gap does not fit its two AUROC values. It refuses a length table that is missing, lists a length twice or a length without answers, has a confidence or share outside 0 to 1, has a share that is not a whole number of answers, lacks a model, a question set, the one-token row or the long rows, or has other totals of answers or of strict right answers than the output baseline. The paper says long answers are right less often at a higher mean final confidence for both models on both question sets, so it also refuses a table where that fails anywhere, comparing the values as printed.
