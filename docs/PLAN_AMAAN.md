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
scripts/
  build_features.py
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

The mean answer-token log prob is recomputed from `token_logprobs` over the answer span and checked against `mean_answer_logprob` in the cache. A mismatch stops the build.

A pilot run labels every row `pilot`. The build looks up each question's real split (fit or val) from the pilot flags in `data/splits.csv`, after checking the file's hash against the run's, and records `split_source` in `features_meta.json`.
Pilot records feed the pilot gate. They are not mixed with the full fit and val runs, which already hold the same questions.
