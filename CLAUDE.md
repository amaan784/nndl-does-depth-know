# Does Depth Know? Project rules

## Workflow

- One branch and one PR per task, opened against `main`. Never push to `main` directly.
- No Co-Authored-By or other coauthor lines in commits or PR bodies.
- Stage explicit paths, not `git add -A`.
- After opening a PR, run the `qa-reviewer` agent (`.claude/agents/qa-reviewer.md`) on it in its own detached worktree. Fix blocking and should-fix findings on the branch, then summarize the findings and fixes in a PR comment. The PR's author merges.
- Docs, PR text and paper text avoid semicolons and em dashes.

## Tests

- Every PR adds tests for what it changes, including an invalid or edge case.
- Run `.venv/bin/pytest -q` before every push. The full suite must pass.
- Tests that download a model or need a GPU are marked `@pytest.mark.slow` or `@pytest.mark.gpu`.

## Invariants

- `data/splits.csv` is fixed. Test IDs never inform fitting, selection or grading rules.
- Every run records seed, model and tokenizer revision, dataset revision, precision and cache schema version.
- Code runs on CUDA (Colab) and MPS (Mac). 8-bit and 4-bit loading is CUDA-only and fails early elsewhere.
- Large outputs (parquet caches, lens checkpoints) live on Drive, not in git.
