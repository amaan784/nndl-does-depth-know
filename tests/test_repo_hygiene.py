"""Guards against committing things that must stay out of git.

The checks are plain functions of a repo root so they can be tested against a
throwaway git repo as well as run on this one.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKSPLIT_PDF = "Does Depth Know_ Detailed Implementation and Paper Plan.pdf"
FORBIDDEN_SUFFIXES = (
    ".pdf", ".parquet", ".safetensors", ".pt", ".pth", ".bin", ".ckpt",
    ".gguf", ".h5", ".npz", ".onnx",
)
EM_DASH = "—"
# Small figure PDFs may be tracked under results/, next to the tables they come from.
FIGURE_PDF_DIRS = ("results/",)
FIGURE_PDF_MAX_BYTES = 1_000_000


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True)


def _require_git(root: Path) -> None:
    if shutil.which("git") is None or _git(root, "rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")


def tracked_files(root: Path) -> list[str]:
    """Tracked paths, NUL-separated so non-ASCII names are not quoted by git."""
    out = _git(root, "ls-files", "-z")
    out.check_returncode()
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def allowed_figure(root: Path, path: str) -> bool:
    """A PDF figure under a figure folder, below the size cap. Deleted files are judged when re-added."""
    p = root / path
    return (path.lower().endswith(".pdf") and path.startswith(FIGURE_PDF_DIRS)
            and (not p.exists() or p.stat().st_size <= FIGURE_PDF_MAX_BYTES))


def forbidden_tracked(root: Path) -> list[str]:
    return [f for f in tracked_files(root)
            if f.lower().endswith(FORBIDDEN_SUFFIXES) and not allowed_figure(root, f)]


def is_ignored(root: Path, path: str) -> bool:
    return _git(root, "check-ignore", "-q", "--no-index", path).returncode == 0


def md_with_em_dash(root: Path) -> list[str]:
    """Tracked Markdown files containing an em dash. Files deleted in the working tree are skipped."""
    bad = []
    for f in tracked_files(root):
        p = root / f
        if f.endswith(".md") and p.exists() and EM_DASH in p.read_text(encoding="utf-8"):
            bad.append(f)
    return bad


# --- checks on this repo ----------------------------------------------------

def test_no_large_or_private_files_tracked():
    _require_git(ROOT)
    bad = forbidden_tracked(ROOT)
    assert not bad, f"tracked files that must stay out of git: {bad}"


def test_worksplit_pdf_is_ignored():
    _require_git(ROOT)
    assert is_ignored(ROOT, WORKSPLIT_PDF), "work-split PDF is not gitignored"


def test_docs_have_no_em_dashes():
    _require_git(ROOT)
    bad = md_with_em_dash(ROOT)
    assert not bad, f"em dashes in: {bad}"


# --- the checks themselves catch bad files ----------------------------------

@pytest.fixture
def scratch_repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    _git(tmp_path, "init", "-q").check_returncode()
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    return tmp_path


def _track(repo: Path, name: str, text: str = "x") -> None:
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-f", name).check_returncode()


@pytest.mark.parametrize("name", ["notes–é.pdf", "model.pth", "cache.parquet", "w.safetensors"])
def test_forbidden_file_is_caught(scratch_repo, name):
    _track(scratch_repo, name)
    assert forbidden_tracked(scratch_repo) == [name]


def test_allowed_files_not_flagged(scratch_repo):
    _track(scratch_repo, "splits.csv")
    _track(scratch_repo, "README.md")
    assert forbidden_tracked(scratch_repo) == []


def _track_sized(repo: Path, name: str, size: int) -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_bytes(b"%PDF" + b"0" * (size - 4))
    _git(repo, "add", "-f", name).check_returncode()


def test_small_figure_pdfs_allowed_only_under_results(scratch_repo):
    _track_sized(scratch_repo, "results/error_analysis/examples.pdf", 30_000)
    _track_sized(scratch_repo, "results/main_table/risk_coverage.pdf", 80_000)
    _track_sized(scratch_repo, "paper/main.pdf", 30_000)  # the paper is submitted separately
    _track_sized(scratch_repo, "notes.pdf", 1_000)
    _track_sized(scratch_repo, "docs/results/fig.pdf", 1_000)  # only the top-level results/
    assert forbidden_tracked(scratch_repo) == ["docs/results/fig.pdf", "notes.pdf", "paper/main.pdf"]


def test_large_figure_pdf_is_caught(scratch_repo):
    _track_sized(scratch_repo, "results/huge.pdf", FIGURE_PDF_MAX_BYTES + 1)
    _track_sized(scratch_repo, "results/ok.pdf", FIGURE_PDF_MAX_BYTES)
    assert forbidden_tracked(scratch_repo) == ["results/huge.pdf"]


def test_only_pdfs_get_the_figure_exception(scratch_repo):
    (scratch_repo / "results").mkdir()
    _track(scratch_repo, "results/scores.parquet")
    _track(scratch_repo, "results/weights.pt")
    assert forbidden_tracked(scratch_repo) == ["results/scores.parquet", "results/weights.pt"]


def test_paper_draft_is_ignored(scratch_repo):
    assert is_ignored(scratch_repo, "paper/main.tex")
    assert is_ignored(scratch_repo, "paper/numbers.tex")
    assert not is_ignored(scratch_repo, "results/main_table/main_table.csv")


def test_gitignore_blocks_worksplit_pdf(scratch_repo):
    assert is_ignored(scratch_repo, WORKSPLIT_PDF)
    assert not is_ignored(scratch_repo, "data/splits.csv")


def test_em_dash_caught_and_deleted_file_skipped(scratch_repo):
    _track(scratch_repo, "bad.md", f"a {EM_DASH} b")
    _track(scratch_repo, "gone.md", "fine")
    (scratch_repo / "gone.md").unlink()  # deleted but not committed
    assert md_with_em_dash(scratch_repo) == ["bad.md"]
