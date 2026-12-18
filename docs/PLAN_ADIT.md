# Adit: generation, grading, tuned lens, and per-layer cache

Scope: everything up to "one question has a grade and a cached layer trace".
Amaan starts from the cache (features and detector). Rahul starts from the frozen detector (held-out, transfer, precision).

## Compute

- **Colab (CUDA)** is used for the main runs and for every quantized (8-bit / 4-bit) run.
- **Apple MPS** is supported for local development. It handles FP16 generation, hooks, lens training on small batches, and all tests. bitsandbytes quantization is CUDA-only, so `int8`/`int4` configs fail early with a clear error on MPS and CPU.
- `device: auto` picks cuda, then mps, then cpu.

## Code layout

```
ddk/
  device.py          # device + precision resolution (cuda / mps / cpu)
  config.py          # run_config.yaml → RunConfig
  data/splits.py     # TriviaQA sampling → data/splits.csv
  grading.py         # normalize, extract, alias-match
  models.py          # load Qwen / SmolLM2 at fp16 / int8 / int4, record revisions
  generate.py        # greedy + sampling (10 answers at T=1.0)
  lens.py            # train / save / load per-model tuned lens
  cache.py           # hooks → per-layer summaries for each answer token
  runner.py          # batched run, checkpoints every 500, resume
  audit.py           # sample 100 exact-match failures
scripts/             # one command each: make_splits, run, cache, show_alignment, train_lens, audit, check_handoff
configs/             # one YAML per model × mode
tests/
```

## PR sequence

| # | Branch | Scope | Done when |
|---|---|---|---|
| 1 | `adit/scaffold` | Package skeleton, config loader, device/precision handling (CUDA + MPS + CPU), pytest, this plan | `pytest` passes on Mac (MPS) |
| 2 | `adit/splits` | Seeded sample of 5,000 from TriviaQA `rc.nocontext` validation: 1,000 fit / 1,000 val / 3,000 test. 200-question pilot drawn from fit ∪ val. Lens-training prompts come from TriviaQA *train* (disjoint). | Tests check counts, unique IDs, and zero overlap. `data/splits.csv` is committed. |
| 3 | `adit/grader` | Prompt template, decoding settings, stop rule, answer extraction, normalization (case, punctuation, articles, whitespace). Stores raw output, extracted answer, matched alias, `correct_strict`, `correct_lenient`. | Unit tests cover the `ex01` fixture and edge cases |
| 4 | `adit/generation` | Model loader + greedy generation. Qwen2.5-1.5B-Instruct FP16 first, then SmolLM2-1.7B-Instruct through the same interface. Model and tokenizer revisions are pinned and recorded. | ~10 short, multi-token, and punctuation-leading answers checked by hand |
| 5 | `adit/cache` | Forward pass over prompt + generated tokens with hooks on residual, attention-out, and MLP-out at each layer. Per (answer token, layer): top token, probability given to the final-layer token, three entropies. Generated-token log-prob is stored too. | **Alignment test:** the cached final-layer prediction at position t−1 equals the model logits for token t |
| 6 | `adit/runner` | Checkpoint every 500 questions, a completed-IDs log, resume. Compact summaries go to Drive. Full hidden states are never written to disk. | An interrupted and resumed run matches a clean run, and the partial last batch is written once |
| - | Pilot run | 200 Qwen questions (logit lens if the tuned lens isn't ready yet) | Handed to Amaan |
| 7 | `adit/tuned-lens` | One lens per model, trained on disjoint train prompts. Saved with model revision and layer order. | Reloaded lens returns one distribution per layer and position |
| 8 | `adit/handoff-check` | Re-grade one answer from the stored text and aliases, rebuild its trace from shuffled rows, locate the first content token | Passes on the pilot |
| - | Dev run | fit + val, both models | Main gate |
| 9 | `adit/modes` | Sampling mode (10 × Qwen, T=1.0), plus 8-bit and 4-bit Qwen (CUDA only) | Smoke-tested on dev data |
| 10 | `adit/audit` | 100 sampled exact-match failures labeled as clear error, paraphrase, or ambiguous, each with a short reason. Lenient rule frozen before test. | `audit.csv` committed |

## Handoff schema (cache schema v1)

**`answers.parquet`**: one row per (run, question, sample)
`run_id, question_id, split, sample_idx, model_name, model_revision, precision, prompt, raw_output, extracted_answer, answer_char_start, answer_char_end, normalized_answer, matched_alias, match_type, correct_strict, correct_lenient, gen_token_ids, answer_token_start, answer_token_end, first_content_token_idx, token_logprobs, mean_answer_logprob`

**`token_layers.parquet`**: one row per (run, question, sample, answer token, layer)
Key: `(run_id, question_id, sample_idx, answer_token_index, layer)`. One file per lens: a tuned-lens cache is written to its own run directory.
Values: `lens, gen_token_id, final_top_token_id, top_token_id, p_top, p_final_token, p_gen_token, entropy_resid, entropy_attn, entropy_mlp`

- `layer` runs 1..L and means the residual stream after decoder layer `layer`. Layer L through the lens equals the model's output logits.
- `answer_token_index` indexes `gen_token_ids`. Token j is predicted from the hidden state at position P + j - 1, where P is the prompt length.
- `p_final_token` is the probability the layer gives to the last layer's top token. `p_gen_token` is the probability it gives to the token actually generated. For greedy runs they are the same token, except at rare fp16 near-ties (1 of 205 SmolLM2 pilot tokens).
- `entropy_resid` decodes the residual stream after the layer with the run's lens (logit or tuned). `entropy_attn` and `entropy_mlp` decode the attention and MLP block outputs with the logit lens, because a tuned-lens translator is trained on the residual stream only. The final RMSNorm is scale-invariant, so these two describe the direction a block writes in, not how much it contributes. They are not entropies of attention weights.
- Rows are written for every token in the answer span. Use `first_content_token_idx` or the span columns in `answers.parquet` to select positions.
- `answers.parquet` gains `answer_token_start`, `answer_token_end` (exclusive), `first_content_token_idx` (nullable Int64), `mean_answer_logprob` and `trace_status` (ok, empty_answer or no_content_token). Empty answers have no `token_layers` rows.
- `first_content_token_idx` is the token holding the first letter or digit of the first answer word that survives normalization. Whole-word articles and quotes are skipped ("The Beatles" gives " Beatles"), but an article-shaped word piece is not ("Annie" gives "An").
- The cache refuses to write if the last-layer lens differs from the model logits by more than 0.1, if the single forward pass gives any generated token a log prob more than 1.0 away from the one recorded at generation, or if more than max(1% of tokens, 2 tokens) are more than 0.1 away (pilot: max 0.043, none over 0.1). The 2-token floor keeps one outlier from failing a short run. Any non-finite value fails. The check holds for greedy and sampled runs, and a position shift breaks it for nearly every token. int8 runs use a looser position test instead, see Modes. The result is in `alignment_check.json`.

**`manifest.json`**: model revision, tokenizer revision, precision, split, seed, cache schema version, lens checkpoint ID, git commit.

## Paper: Abstract through Experimental setup

- Abstract: three sentences now, plus a headline-result sentence once Rahul's table is in.
- Introduction: the choice to trust an answer or abstain, why answers with similar confidence can still have different layer trajectories, the research question, and the specific tests.
- Related work: tuned lens, TriLens, semantic entropy, Kim et al.
- Experimental setup: the models, the 1,000/1,000/3,000 partition, and the disjoint lens prompts. Then greedy decoding, alias grading, and the audit. Then what is cached per layer and token.
- My section ends where a question has a grade and a cached trace. Amaan's begins there.

`matched_alias` is filled for strict and lenient matches. Use `match_type` or `correct_strict` to tell them apart, never `matched_alias IS NOT NULL`. `answer_char_start` and `answer_char_end` index into `raw_output`.

`answers.parquet` also carries `question`, `aliases`, `prompt_token_ids` and `stopped_by` (eos, newline or length) so a grade can be traced without reloading the dataset.

**`manifest.json`** also records `generation_settings` (every decoding knob, set explicitly) and `hub_generation_config_replaced`. Hub defaults are replaced at load time because Qwen2.5 ships `repetition_penalty 1.1`, `top_k 20`, `top_p 0.8` and `temperature 0.7`, which would otherwise leak into greedy decoding.

### Paper numbers

The paper is drafted outside git (`paper/` is ignored) and submitted separately. The numbers it cites come from files in git, so each one can be rebuilt from the repo.

```bash
# copy what the paper cites from a ddk-outputs folder (Drive handover or Modal volume) into results/
python scripts/paper_numbers.py collect --outputs /path/to/ddk-outputs
# one LaTeX macro per number, written to paper/numbers.tex for the local draft
python scripts/paper_numbers.py write
```

- `collect` copies `main_table/main_table.csv` and its meta, both `lens_meta.json` files and the six fp16 greedy run manifests into `results/`. It checks each fp16 run against `data/splits.csv`, its config and the code (model and tokenizer revision, precision, split, seed, batch size, max new tokens, question order and count, splits hash, greedy, logit lens, grader and prompt version) and refuses answers from another run, a run made from uncommitted code, a failed alignment check and a manifest that does not record its GPU, library versions, commit, dataset revision or layer count. It summarizes each run in `results/fp16_runs/run_summary.csv`: answers, strict and lenient correct, empty answers, answer-token counts, and the alignment gaps. If any source is missing or any run fails a check, it writes nothing.
- `write` reads `data/`, `configs/`, the grader constants and `results/`. A number whose source is missing becomes `\pending{...}`, which prints in red. The audit has macros for each model (`\QwenAuditParaphraseShare`) and one set for both (`\AuditParaphraseShare`). The second set becomes pending when the two models' shares differ.
- `write` checks the sources against each other every time, since `configs/`, `data/` and `results/` can change after `collect`. It refuses: split counts that disagree with `splits_meta.json`, run, lens or detector revisions that differ from the configs, a dataset revision that differs from `splits_meta.json`, a grader or prompt version the code no longer has, a lens that did not pass or was trained on another `splits.csv`, layer counts that differ, a main table that does not cover all test questions or whose wrong counts differ from the test runs, a precision fp16 row that differs from the Qwen run or the main table, a main table that differs from its meta file, a main or precision table without its meta file, precision results from another frozen detector, runs from different commits or GPUs, a missing run, empty values, two lenses trained on different sizes, audit labels that do not add up or do not match `audit.csv`, an `audit.csv` without first-pass labels, and audit labels that are not one of the three.
- The answer-token, single-token and first-content ranges span all six runs (fit, val and test for both models).
- The blind check compares `data/audit_blind_check.csv` with `first_pass_label` and the second pass:
  - `\BlindN` rows, `\BlindAgreeFirst` matching the first pass and `\BlindAgreeSecond` the second
  - `\BlindOutvoted` rows where the two passes outvoted the person, so a disagreement did not always change a label
  - `\AuditRelabeled` final labels that differ from the first pass

  It refuses a blind row that is repeated, is not in the audit, names another model, has no valid label or is missing from the second pass, and a file without a model column.
- The transfer (`\NumNQ`, `\QwenNQAcc`, `\QwenNQSelGap` and its interval, the same for SmolLM2) comes from the strict rows of `results/transfer/transfer.csv`. It refuses:
  - TriviaQA rows (AUROC, interval and gain) that differ from the main table, empty cells included
  - a Natural Questions gain that is not the selected AUROC minus confidence's, or lies outside its interval
  - counts that differ from `transfer_meta.json` or between the models, or a missing meta
  - a model without a selected row
- The section numbers each print as pending while their file is missing:
  - The other main-table rows (`\QwenFAUROC`, `\QwenRAUROC`, `\QwenScalarsAUROC`, the attention and MLP entropies, `\SmolEntResidAUROC`, `\QwenScalarsEntResidAUROC`), the range of d, f and r (`\SettleAUROCLow` to `\SettleAUROCHigh`) and the bootstrap (`\BootReplicates`, `\CILevel`). It refuses a row that is missing or repeated, a bootstrap that skipped replicates, and two models bootstrapped differently.
  - 8-bit on the matched questions (`\MatchedAUROCEightBit`, `\MatchedEightBitGap` and its interval), their accuracy `\MatchedAcc`, and how often each precision keeps the fp16 answer (`\SameAnswerEightBit`, `\SameAnswerFourBit`). It refuses precisions compared on different matched questions or with different grades on them, right and wrong counts that do not add up, and a same-answer share that does not fit its count.
  - How often adding earlier layers to the output baseline clearly helps or hurts on TriviaQA test and Natural Questions: `\LayerAddN`, `\LayerAddGains`, `\LayerAddLosses` under the strict grade and the fixed penalty, and `\LayerAddAllN`, `\LayerAddAllGains`, `\LayerAddAllLosses` over both grades and both penalty rules. A clear gain is an interval above zero. It refuses a repeated setting, a missing gap, a gap outside its interval, a strict fixed-penalty count other than 12 and a count over every setting other than 48.
  - The error analysis (`\ErrN`, the quartile confidence bounds, mean d, f and risk in the lowest and highest quartile, and the `\Ex...` numbers of the three example traces). `\ErrReviewCandidates` counts the reviewed errors and `\ErrReviewHumanPending` those whose status does not say a person confirmed the note. Once every status does, `\ErrReviewLowN` and `\ErrReviewHighN` count the least and most confident cases and `\ErrReviewHighArtifacts` the confident ones the strict grade wrongly rejects. `\ErrReviewLowRiskMin` is the lowest detector risk percentile among the least confident and `\ErrReviewHighRiskMax` the highest among the most confident, both over every test answer, rounded down and up so that "or more" and "or less" stay true. `\ExOverturnAgain` is the one later layer where the overturned answer returns. It prints as pending without the main table, which it is checked against. It refuses an analysis of another model, grade or detector than the main table's, a wrong-answer count that differs from it, quartiles that leave out any wrong answer, overlap or are out of order, repeated reviewed cases, a missing example, and an example depth or run that does not fit the layer count. It also refuses a note of an unknown kind, a least confident case that is not a clear error, a reviewed case from a middle quartile, and an overturned answer that tops any layer outside its run and one later layer, or a later layer right next to the run.

## Tuned lens

- One lens per model, following Belrose et al. (2023). Layer l < L uses `unembed(final_norm(h + W_l h + b_l))`. Layer L uses the model's own head, so a tuned-lens cache still reproduces the model output exactly.
- Translators start at identity, which is the logit lens, and are trained to minimize KL(model final distribution || lens distribution).
- Training text: rendered chat prompt plus the reference answer for the 5,000 `lens` questions (TriviaQA train). 10% is held out. The answer only supplies realistic answer-position inputs. The target is the model's own distribution, so no label leaks, though the text is not the model's own generation and no end-of-turn token follows it.
- The chat template before the question (31 tokens for Qwen, 32 for SmolLM2) is identical in every prompt, so those positions are masked out of training and of the held-out KL. Held-out KL therefore covers only positions from the question onward.
- Defaults: 1 epoch, batch 8, 256 random positions per batch, Adam lr 1e-3 with warmup and linear decay (the peak multiplier is about 0.91), seed from the run config.
- Overlap note for the paper: IDs are disjoint, but under grader normalization 40 of the 5,000 experiment questions nearly duplicate a TriviaQA train question, and 2 of those (1 val, 1 test) are lens prompts. The lens never sees answers as labels, so the effect is negligible.
- Train: `python scripts/train_lens.py --config configs/qwen_fp16_pilot.yaml --out <dir>`. It saves nothing unless the tuned lens beats the logit lens on held-out KL at every layer below the last, and it checks that the reloaded lens reproduces the held-out KL before moving it into place. `load_lens` refuses a checkpoint without `passed: true`.
- Saved as `translators.safetensors` plus `lens_meta.json`: model name, revision, precision, dtype and device, layer order, train config with `prefix_len`, train and holdout ID hashes, dataset revision, splits-file hash, git commit, and per-layer held-out KL for both lenses. Loading checks model name, revision, layer count and format, and adds the weights' sha256 and path, which the cache records in the run manifest.
- Cache with it: `python scripts/cache.py --run-dir <run> --lens <dir>` on a copy of the run directory, since there is one token_layers file per lens. The script refuses to replace a cache built with a different lens unless given `--force`. Only the residual view uses the tuned lens.

## Running

```bash
python scripts/run.py --config configs/qwen_fp16_pilot.yaml            # generate, grade, cache (logit lens)
python scripts/run.py --config configs/qwen_fp16_pilot.yaml --lens DIR # tuned lens, run_id gets _tuned
python scripts/run.py --config ... --no-cache                          # generate and grade only
```

- A `--lens` run writes to `<run_id>_tuned`, so logit-lens and tuned-lens runs live side by side and never resume into each other. On the same device and batch size the tuned run's answers are identical to the logit run's, which is a free consistency check.
- Output: `<output_dir>/<run_id>/` with `answers.parquet`, `token_layers.parquet`, `manifest.json`, `alignment_check.json`, `run_config.yaml` and `progress.json`. Point `output_dir` at Drive on Colab.
- Checkpoints every `checkpoint_every` questions (default 500). Each chunk is generated, graded and cached, its shards are written atomically, and only then is the chunk recorded in `progress.json`. Re-running the same command resumes. A chunk written but not recorded is redone, so it appears once.
- Batches are cut within each chunk, so a resumed run feeds the model the same batches as a clean run. Sampled runs seed each batch from (seed, batch start).
- A resume is refused if the config (except `output_dir`), model revision, precision, device type, lens weights, prompt, grader or cache schema version, or question list changed. `output_dir` is excluded so a run directory can move, and `--output-dir` overrides it.
- On resume every recorded chunk's shards are checked against the row counts in `progress.json`. A missing or truncated shard (for example Drive synced `progress.json` first) cuts progress back to the last good chunk. Writes are flushed to disk before the rename.
- Every process that works on a run is a session in `progress.json` and the manifest (time, device, platform, git commit, library versions). `mixed_environment` flags a run whose sessions differ.
- The final join checks the question order, one row per (question, sample), `num_samples` rows per question, and that `token_layers` has exactly the span tokens times layers.
- `batch_size` (default 8) is part of the run config because fp16 outputs depend on batch composition.
- Pilot timing on an M-series Mac (MPS): 200 questions in about 2 minutes per model, including the cache.

## Modes

| Config | Decoding | Precision | Notes |
|---|---|---|---|
| `qwen_sample10_{pilot,fit,val}` | 10 samples, T=1.0, top_k off, top_p 1.0 | fp16 | `sample_idx` 0..9. Each batch is seeded from (seed, batch start), so a resume or a tuned-lens rerun reproduces every sample |
| `qwen_int8_{pilot,fit,val}` | greedy | LLM.int8, threshold 6.0 | CUDA only |
| `qwen_int4_{pilot,fit,val}` | greedy | NF4, fp16 compute, no double quantization | CUDA only |

- Every bitsandbytes setting is explicit (`QUANT_SETTINGS` in `ddk/models.py`), recorded in the manifest as `quantization`, and part of the resume fingerprint. The manifest records the bitsandbytes version.
- The output head and final norm stay fp16. Loading fails if the head is quantized, since every lens reads it.
- int8 cache is an approximation of the generation pass. LLM.int8 handles outlier columns in fp16 and chooses them from all tokens in each matrix multiply, so a token's result depends on the tokens computed with it. Generation adds one token per step and the cache runs the whole sequence at once, so they differ well past fp16 noise. Colab T4, 64 pilot questions: max generated log-prob diff 1.01, 59 of 191 tokens over 0.1, cache top token equal to the generated token for 173 of 191 (90.6%). int4 and sampled runs stay within the exact bounds (max 0.023 and 0.049).
- For int8, `alignment_check.json` has `profile: int8_approximate`. It passes if the lens reproduces the model logits (0.1), at least 70% of tokens have the cache's top token equal to the generated one, and at most 60% are more than 0.1 away. A one-position shift gives about 0% agreement and moves every token, so it still fails (tested). A bug hitting only a minority of answers could pass the int8 test, so fine-grained alignment rests on the fp16 and int4 runs, which share the same capture and span code under the exact bounds. Every other precision uses `profile: exact`. The paper reports int8 features as computed by a single forward pass over the generated text.
- bitsandbytes is pinned to 0.50.2, the version the Colab GPU test ran with.
- The tuned lens was trained on fp16 activations, so on int8 or int4 runs it is an approximation. The notebook runs quantized modes with the logit lens only. A tuned-lens cache of a quantized run records `lens_precision: fp16` and `lens_precision_matches_run: false`, and `scripts/run.py` warns.
- The resume fingerprint adds `quantization` only for int8 and int4, so fp16 runs made before this change still resume. A test pins the fp16 fingerprint.
- Each session records the GPU model (`accelerator`, for example Tesla T4) and the bitsandbytes version. `mixed_environment` compares device, GPU model, git commit and the torch, transformers and bitsandbytes versions, and a resume in a different environment prints a warning. A Colab disconnect can land on another GPU type, so check this flag on the 10-sample and quantized runs.
- `token_logprobs` are log softmax of the raw logits. At T=1.0 with no top_k or top_p that is the sampling distribution, so they are valid sequence log likelihoods for sampled runs. At any other temperature they are not. A row stopped by end of turn has no log prob for that token, and a row stopped by a newline includes the newline token.
- Each batch seed depends on (seed, batch start) only, so pilot, fit and val reuse the same seed sequence. Samples within a split are independent, but sampling noise is not independent across splits.
- Cost: the 10-sample runs cache 10x the answers. On the Mac, 200 sampled answers take about 2 minutes, which extrapolates to about 8 hours for pilot, fit and val with both lenses.
- For sampled runs the alignment check compares log probs, not the top token, so it holds although sampled tokens are often far from the top prediction. Mac smoke run, 20 pilot questions x 10 samples: max log-prob diff 0.037, none over 0.1, handoff check with recompute passes for both lenses, tuned-lens rerun reproduces all 200 samples. Strict accuracy 0.14 against 0.265 greedy on the same questions.
- Run the GPU test on Colab before the full runs: `DDK_LENS_DIR=<lens dir> python -m pytest -q -s -m gpu tests/test_modes_gpu.py`. It runs int8 and int4 on 64 pilot questions and prints their alignment statistics (the baseline for the int8 and int4 bounds), checks that 10-sample generation reproduces on CUDA and reports peak memory, and loads the tuned lens on int4.

## Failure audit

- `python scripts/audit.py sample --root <outputs> --out data/audit.csv` draws 25 strict failures per (model, split) from the fp16 greedy logit-lens fit and val runs (seed 20261205). Test data is never read. It refuses runs graded by another grader version. Next to the CSV it writes `audit_sample.json`: the source runs, each stratum's answer and failure counts, and a hash of the sampled rows. The notebook has a cell for it.
- Every strict failure is eligible, including empty answers. Aliases are stored as a JSON list. Rows whose question was also drawn for the other model are flagged (`same_question_other_model`) so they get consistent labels.
- Each row gets a label and a one-line reason. Labels are read case and space insensitively:

| Label | Meaning |
|---|---|
| `clear_error` | The answer is wrong |
| `paraphrase` | The answer is right but does not exactly match an alias (a missed alias, a fuller or shorter name, a spelling variant) |
| `ambiguous` | The question or aliases allow more than one reading, or the answer cannot be judged |

- `python scripts/audit.py summarize` checks that the CSV still holds exactly the sampled rows, validates the labels and regrades every row with the current grader. It writes `data/audit_summary.json` with:
  - label counts overall and per model
  - the share of strict failures that are actually right, per model, raw and reweighted by each stratum's failure count (the strata are equal in size, not proportional)
  - the lenient rule's recall (paraphrases it credits) and precision (credited rows that are paraphrases), each as k, n, rate and a 95% Wilson interval. Few failures are lenient-credited, so precision rests on a small n, and ambiguous rows count against it
- Freeze: the summary stores a hash of what the grader does on the 100 rows (extracted answer, strict, lenient, match type). A test regrades and compares, so a change in grading behavior, in `ddk/grading.py` or the stop rule it uses, fails until a new audit is done and `GRADER_VERSION` is bumped. Comment edits pass. The hashed text ends lines in `\n` on every platform, so the check gives the same answer on Windows, Mac and Linux. The first v2 hash was computed on Windows with `\r\n` and was refreshed for that reason only. A test confirms the current grading still gives the original Windows hash.
- How it was labeled: two separate passes by Claude Opus 5.5 read all 100 rows. The second pass saw only the question, the answer and the accepted answers, and its labels are in `data/audit_second_pass.csv`. The first pass could also see the lenient grade. They agreed on 97 rows (Cohen's kappa 0.90) and differ on `a003`, `a011` and `a041`. The paper has to say this, and not call the labels hand-made.
- How it was checked: Adit labeled 22 rows again without seeing their labels. They are the 16 rows the first pass called paraphrase or ambiguous and 6 of its 84 clear errors. Two of those 6, `a011` and `a041`, are rows where the passes disagreed. So the agreement does not stand for all 100 rows. The labels are in `data/audit_blind_check.csv`. They match the first pass on 19 rows and the second on 20. They differ from the first pass on `a003`, `a041` and `a074`.
- How the differences were settled: a row with three labels takes the majority. The other 78 rows have two labels, which agree. This changes two rows. `a003` goes from ambiguous to paraphrase, since oil is a liquid fat and "Fats and oils" is an accepted answer. `a041` goes from clear error to ambiguous, since the question names no measure and the answer depends on it. `a011` stays a clear error and `a074` stays ambiguous. A test holds `label` to this rule.
- What the paper should say about that rule: it was chosen after all the labels were known. An earlier version settled `a003`, `a011` and `a041` by looking up the facts, each time to the first pass's label. Two of the three votes come from the same model, so on `a074` they outvote the person. Taking Adit's label on every row they checked would give the same paraphrase shares, 6 of 50 and 5 of 50. The one row between the two models is not evidence of a difference.
- `first_pass_label` in `data/audit.csv` keeps the first pass's labels, and the agreement and kappa are computed from it. A check may change `label`, never `first_pass_label`.
- Result: 83 clear errors, 11 paraphrases and 6 ambiguous. The paraphrases are strict failures that are right answers in other words. They are 6 of 50 for Qwen (12%, 95% interval 6% to 24%) and 5 of 50 for SmolLM2 (10%, 4% to 21%), so the strict label counts some right answers as wrong. The lenient rule credits 3 of the 11 paraphrases and 1 clear error. The grader stays at v2.
- The detectors and the main table use the strict label only, so a change to the lenient rule alone would not change their numbers.

## Handoff check

`python scripts/check_handoff.py --root <outputs> [--recompute N]` checks every run under a directory, as the detector will read it. Run it from the repo root so `data/splits.csv` is found. It writes `handoff_check.json` into each run directory (also when a run cannot be read), fails unfinished runs, skips generation-only runs with a message, and exits 1 on any failure.

| Check | What it verifies |
|---|---|
| schema | Documented columns present, rows present, keys unique, `first_content_token_idx` is Int64, one lens per file |
| manifest | Provenance fields present and non-null, versions match the code, answers agree with the manifest on run, model, precision and split |
| coverage | Questions equal the split in `data/splits.csv` in order (a prefix for `--limit` runs), the splits file hash matches, `n_questions` matches, each question has samples 0..num_samples-1 |
| regrade | Every answer re-graded from `raw_output` and `aliases` reproduces all six grade fields, and the character span holds the extracted answer |
| layers | Rows exist for exactly the answer-span tokens, each with layers 1..L once |
| values | Every value finite, probabilities in [0, 1], entropies in [0, log V], no probability above `p_top` |
| trace | Reader contract: trajectories rebuilt by key from shuffled rows equal the ordered ones |
| tokens | `gen_token_id` matches `gen_token_ids`, `final_top_token_id` constant per token, last-layer top equals it |
| first | First content token lies in the span and covers the character the cache treats as the answer start |
| spans | Span columns recomputed from the stored tokens match (needs the tokenizer) |
| recompute | `--recompute N` loads the model and lens and re-runs the cache for N sampled answers, comparing every value (probabilities within 0.02, entropies within 0.05, top token on 95% of rows) |
| pair | A `_tuned` run has the same device, batch size, precision and decoding as its logit run, the same answers, attn and mlp entropies and last layer. Differences are named |

The file checks cannot see a value stored under the wrong layer or token, because such a mislabelling is self-consistent. Only `recompute` can. On the pilot, reversing layers 1 to 27 of a Qwen tuned run passes every file check and fails `recompute` with probability differences up to 0.94.

### Colab

`notebooks/colab.ipynb` clones a branch, installs `requirements-cuda.txt`, mounts Drive, runs the fast tests and a 10-question smoke run, trains both tuned lenses, then runs pilot, fit and val for both models with outputs on Drive. Every cell can be re-run after a disconnect. Library versions are pinned in `requirements.txt` to the ones the suite and the pilot used. Main runs should all come from one device type, since fp16 outputs depend on it.
