# Running everything on Modal

`modal_app.py` runs every stage of both plans on Modal GPUs:

- Adit's runs: tuned lenses, pilot, fit and val, the sampling and quantized modes, the handoff check and the audit sample.
- Amaan's analysis: pilot gate, features, freeze, held-out runs, semantic entropy and the main table.
- Rahul's precision runs and scores, and the transfer to Natural Questions.

The stages and their commands live in `ddk/stages.py`. Each step is the same `python scripts/...` command the plans give, run from the repo root.

## Setup, once

```bash
pip install modal==1.6.3
modal setup          # opens a browser to log in and saves a token
```

The first `modal run` builds the worker image, and later runs reuse it. The image holds:

- Python 3.12, torch 2.9.1, the pinned `requirements.txt` and bitsandbytes 0.50.2
- both models at their pinned revisions
- `microsoft/deberta-large-mnli`
- both TriviaQA splits, and the Natural Questions Open validation split

## How a run works

- **Code.** Workers clone the commit that `--ref` names (default `main`), as the Colab notebook does. Push a branch before you run it. Every run records that commit.
- **GPU.** Every GPU step runs on an L4 (`GPU` in `modal_app.py`). fp16 outputs depend on the device type, so keep one GPU type for all main runs. The int8 and int4 alignment bounds were measured on a Colab T4, so run `gpu-check` before the quantized runs to check them on the L4.
- **No hub calls.** Workers run with `HF_HUB_OFFLINE=1`, since the weights and data are in the image. Only semantic entropy and the slow tests go online, to look up the NLI model's commit. Hub kernels are off (`use_kernels=False` in both model loaders, and `USE_HUB_KERNELS=0`). transformers 5.26 would otherwise swap unpinned layer code from the Hub into every CUDA model at load time, on Colab too.
- **Lanes.** A stage runs its lanes side by side, one container each. The steps of a lane run one after another.
- **Detached runs.** A conductor container starts the lanes and waits for them. So `modal run --detach` keeps going after the laptop disconnects. The conductor plans the stages from the pushed commit, so local edits never change what runs. Before you run a group again, check `modal app list` and stop any earlier app still running it, since two apps would write the same run folders.
- **Saving and resuming.** Lanes commit the volume every 5 minutes and after each step. A run that stops resumes from its last checkpoint when its stage runs again, and a lost container is retried twice.
- **Missing inputs.** A step whose inputs are missing does not start. Its stage fails and names the missing paths, and later stages do not start.
- **Steps that never repeat.** A trained lens is never replaced, because a new lens would not match the tuned runs cached with the old one. A freeze is never redone, because held-out runs may already use it. The audit sample and semantic entropy are also made once. To redo one, delete its folder on the volume first. A freeze may be redone only before any test-split step has run. After that, a new freeze would let test results inform selection.
- **The test split.** Every step that names a test config or test run waits for both `frozen_config.yaml` files. So no test run exists before both freezes, and test data cannot reach fitting or selection.

Outputs go to the Modal volume `ddk-outputs`, mounted at `/vol` in every worker:

| Folder | Holds |
|---|---|
| `outputs/<run_id>` | run directories from `scripts/run.py`, as on Drive |
| `smoke/` | the 10-question smoke run |
| `lens/<model>` | tuned lenses, `qwen25-1.5b` and `smollm2-1.7b` |
| `features/<run_id>` | features, and `heldout_scores.parquet` for the precision scores |
| `reports/pilot/<run_id>` | pilot reports |
| `frozen/<model>` | `feature_spec.yaml`, `validation_results.csv`, `frozen_config.yaml` |
| `semantic/qwen25-1.5b` | semantic entropy on the 500 subset questions |
| `main_table/` | the held-out main table, figure and scores |
| `audit/audit.csv` | the 100 failures to label |
| `transfer/` | `transfer.csv` and `transfer_meta.json`, with the Natural Questions table in `transfer/nq_open` |

## Stages, in order

Print any stage's commands without a Modal account:

```bash
python -m ddk.stages pilot,pilot-gate     # or all
```

| Stage | GPU | What it runs | Plan |
|---|---|---|---|
| `check` | no | the fast test suite in the worker image | |
| `slow-check` | yes | the `slow` tests, which load both models, the NLI model and the datasets | |
| `smoke` | yes | 10 Qwen pilot questions, into `smoke/` | Adit |
| `lens` | yes | one tuned lens per model | Adit |
| `gpu-check` | yes | `tests/test_modes_gpu.py` with the Qwen lens | Adit |
| `pilot` | yes | the 200-question pilot for both models, logit then tuned lens | Adit |
| `pilot-gate` | no | pilot features and the pilot report for both lenses | Amaan |
| `dev` | yes | fit and val runs for both models and both lenses | Adit |
| `modes` | yes | 10-sample Qwen runs with both lenses, 8-bit and 4-bit with the logit lens, on pilot, fit and val | Adit |
| `handoff` | yes | `check_handoff.py --root /vol/outputs --recompute 5` | Adit |
| `audit` | no | the audit sample from fit and val | Adit |
| `features` | no | fit and val features for both lenses | Amaan |
| `freeze` | no | select on val and freeze each model on its tuned-lens features | Amaan |
| `heldout` | yes | test runs for both models and lenses, and the 10-sample Qwen run on the 500 subset questions | Amaan |
| `precision` | yes | 8-bit and 4-bit Qwen test runs, with the logit lens and the fp16 tuned lens | Rahul |
| `test-features` | no | test features for both lenses | Amaan |
| `semantic` | yes | semantic entropy on the subset | Amaan |
| `main-table` | no | the held-out main table | Amaan |
| `precision-scores` | no | the frozen Qwen detector's scores on the fp16, 8-bit and 4-bit test runs | Rahul |
| `transfer` | yes | Natural Questions runs for both models and lenses, one lane per run | Rahul |
| `transfer-check` | yes | `check_handoff.py` on the four Natural Questions runs | Rahul |
| `transfer-features` | no | Natural Questions features for both lenses | Rahul |
| `transfer-table` | no | the Natural Questions table and its comparison with the main table | Rahul |

Run them in groups, each after the last has passed:

```bash
modal run --detach modal_app.py --stage check,smoke,lens,gpu-check,pilot,pilot-gate
modal run --detach modal_app.py --stage dev,modes,handoff,audit,features
modal run --detach modal_app.py --stage freeze,heldout,test-features,semantic,main-table
modal run --detach modal_app.py --stage precision,precision-scores
modal run --detach modal_app.py --stage transfer,transfer-check,transfer-features,transfer-table
```

- Read the pilot report before the second group. A weak pilot result is still a valid result.
- Label and summarize the audit before the third group, so the lenient rule is frozen before test is graded. See below.
- Stages run in plan order, whatever order `--stage` lists them in. `--stage all` runs every stage, but one call's conductor stops after 24 hours. Run a group again to resume it. A finished run loads its model, sees it is complete and stops.

## Measured times

From the full run on December 9, 2026, at commit 8c374ff, and the transfer run on December 16, 2026, at commit 1f2bce5, one L4 per lane. Each time includes loading the model. A stage takes as long as its longest lane.

| Stage | Step | Minutes |
|---|---|---|
| `check` | the fast suite in the worker image | 2.0 |
| `smoke` | 10 Qwen questions | 0.4 |
| `lens` | the Qwen lens, the SmolLM2 lens | 7.7, 3.7 |
| `gpu-check` | 8-bit, 4-bit and sampling checks with the tuned lens | 4.0 |
| `pilot` | one 200-question run, Qwen and SmolLM2 | 1.2 to 1.3, 0.8 |
| `dev` | one 1,000-question run, Qwen and SmolLM2 | 5.0 to 5.2, 3.0 to 3.1 |
| `modes` | one 10-sample run on pilot, on fit or val | 8.9 to 9.1, 43.0 to 44.0 |
| `modes` | 8-bit on pilot, on fit or val | 2.3, 9.8 to 9.9 |
| `modes` | 4-bit on pilot, on fit or val | 1.5, 5.9 to 6.0 |
| `heldout` | one 3,000-question run, Qwen and SmolLM2 | 14.2 to 14.3, 8.4 to 8.5 |
| `heldout` | 10 samples on the first 500 test questions, no cache | 1.5 |
| `precision` | one 3,000-question run, 8-bit and 4-bit | 21.9, 16.7 to 17.0 |
| `semantic` | NLI clustering on the 500-question subset | 8.1 |
| `transfer` | one 3,606-question Natural Questions run, Qwen and SmolLM2 | 15.9 to 18.3, 10.6 to 11.3 |
| `transfer-check` | the handoff check on one model's two runs | 0.5 to 0.6 |
| `transfer-table` | the comparison with 1,000 bootstrap draws | 0.6 to 0.8 |
| CPU stages | each features, freeze, score, audit or main table step | 0.4 or less |

The 10-sample runs each have their own lane, so `modes` takes about 45 minutes. In one lane they took over three hours.

## Following and downloading

```bash
modal app list                                           # the app id of a detached run
modal app logs <app id> -f                               # follow it
modal volume ls ddk-outputs outputs
modal volume get ddk-outputs main_table ./modal_results/main_table
modal volume get ddk-outputs audit/audit.csv data/audit.csv
modal volume get ddk-outputs audit/audit_sample.json data/audit_sample.json
```

Copy what the paper needs to Drive, so large outputs stay out of git. Label the audit file, then run `python scripts/audit.py summarize` locally and commit `data/audit.csv`, `data/audit_sample.json` and `data/audit_summary.json`. `summarize` needs `audit_sample.json` next to the CSV.

## Transfer to Natural Questions

The detectors frozen on TriviaQA score Natural Questions Open with no refitting, no new selection and the same tuned lenses.

- **Questions.** `data/nq_open.csv` lists 3,606 of the 3,610 validation questions at a pinned revision. `scripts/make_nq_questions.py` builds it. The rule was fixed before any model ran: leave out questions whose accepted answers are all empty after normalization (2), and questions that are also in `data/splits.csv` (2, one val and one lens prompt). `data/nq_open_meta.json` names all four. The dataset has no IDs, so `nq_0012` is row 12.
- **Runs.** `configs/*_fp16_nq.yaml` differ from the test configs only in the questions and the run ID. Manifests record the dataset and its revision, and `check_handoff.py` checks these runs against `data/nq_open.csv`.
- **Tables.** `main_table.py --splits data/nq_open.csv` writes the same table as for TriviaQA, into `transfer/nq_open`. `transfer.py` then writes `transfer/transfer.csv`: AUROC on both sets, the change, and each method's gain over confidence, with 95% intervals. Each set's intervals are the ones in its own main table.
- **Checks.** `transfer.py` refuses two tables that do not share the frozen file, model revision, lens checkpoint and precision, or that lack a listed question.
- **Grading.** Natural Questions lists fewer accepted answers per question than TriviaQA, so more right answers are likely to fail the strict rule. The table repeats every row with the lenient label as a check. The failure audit covers TriviaQA only.

The result, with the strict label and 95% intervals. The files are in `results/transfer/`.

| Model | Accuracy, TriviaQA to NQ | Selected detector AUROC, TriviaQA to NQ | Change | Gain over confidence on NQ |
|---|---|---|---|---|
| Qwen | 32.5% to 10.5% | 0.835 to 0.817 | -0.018 (-0.042 to 0.008) | 0.041 (0.022 to 0.060) |
| SmolLM2 | 29.6% to 10.0% | 0.813 to 0.786 | -0.027 (-0.056 to 0.003) | 0.026 (0.008 to 0.045) |

The detectors still beat final confidence on questions from another source. The intervals of the change include zero but are wide, so they do not show that nothing was lost. With the lenient label the gains are 0.038 and 0.025. Qwen's change is then -0.026 (-0.052 to 0.000), right at the edge, so a small drop for Qwen is likely.

## Run by hand

The matched-answer precision tables and the error analysis have no stage. Run `scripts/evaluate_precision.py` and `scripts/error_analysis.py` on a downloaded copy of the outputs.
