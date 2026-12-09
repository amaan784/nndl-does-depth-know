# Does Depth Know? Project rules

## Workflow

- One branch and one PR per task, opened against `main`. Never push to `main` directly.
- No Co-Authored-By or other coauthor lines in commits or PR bodies.
- Stage explicit paths, not `git add -A`.
- After opening a PR, the author creates a detached worktree of the branch (`git worktree add <dir> origin/<branch> --detach`) and runs the `qa-reviewer` agent (`.claude/agents/qa-reviewer.md`) in it. Fix blocking and should-fix findings on the branch, then summarize the findings and fixes in a PR comment. Remove the worktree afterwards. The PR author decides every finding and merges.
- Docs, PR text and paper text avoid semicolons and em dashes.

## Tests

- Every PR adds tests for what it changes, including an invalid or edge case.
- Run `.venv/bin/pytest -q` before every push. It runs the fast suite, which must pass.
- Tests that download a model or need a GPU are marked `@pytest.mark.slow` or `@pytest.mark.gpu` and run with `pytest -m slow` or `pytest -m gpu`. Run them when a PR touches what they cover.
- From a worktree, run tests as `PYTHONPATH=$PWD <main-checkout>/.venv/bin/python -m pytest -q` so the worktree's code is imported.
- `tests/test_repo_hygiene.py` enforces the em dash rule for tracked Markdown. Semicolons are checked by review only, since code blocks use them.

## Invariants

- `data/splits.csv` is fixed. Test IDs never inform fitting, selection or grading rules.
- Every run records seed, model and tokenizer revision, dataset revision, precision and cache schema version.
- Code runs on CUDA (Colab or Modal) and MPS (Mac). 8-bit and 4-bit loading is CUDA-only and fails early elsewhere.
- Large outputs (parquet caches, lens checkpoints) live on Drive or the `ddk-outputs` Modal volume, not in git.
