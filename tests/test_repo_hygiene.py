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


def indexed_sizes(root: Path) -> dict[str, int]:
    """Size of each tracked file as staged or committed, not as it is on disk."""
    out = _git(root, "ls-files", "-s", "-z")
    out.check_returncode()
    paths, objects = [], []
    for entry in out.stdout.decode("utf-8").split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            paths.append(path)
            objects.append(meta.split()[1])
    if not objects:
        return {}
    batch = subprocess.run(["git", "cat-file", "--batch-check=%(objectsize)"], cwd=root, capture_output=True,
                           input="\n".join(objects) + "\n", text=True)
    batch.check_returncode()
    return dict(zip(paths, (int(n) for n in batch.stdout.split())))


def allowed_figure(path: str, size: int) -> bool:
    """A PDF figure under results/, below the size cap."""
    return path.lower().endswith(".pdf") and path.startswith(FIGURE_PDF_DIRS) and size <= FIGURE_PDF_MAX_BYTES


def tracked_but_ignored(root: Path) -> list[str]:
    """Tracked files that the ignore rules match, which only a forced add puts in git."""
    out = _git(root, "ls-files", "-z", "-c", "-i", "--exclude-standard")
    out.check_returncode()
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def forbidden_tracked(root: Path) -> list[str]:
    bad = {f for f, size in indexed_sizes(root).items()
           if f.lower().endswith(FORBIDDEN_SUFFIXES) and not allowed_figure(f, size)}
    return sorted(bad | set(tracked_but_ignored(root)))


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
    # only the top-level paper/ folder
    assert not is_ignored(scratch_repo, "results/paper/fig.csv")
    assert not is_ignored(scratch_repo, "docs/paper/notes.md")


def test_force_added_ignored_file_is_caught_even_as_a_small_result_pdf(scratch_repo):
    _track_sized(scratch_repo, f"results/{WORKSPLIT_PDF}", 74_000)
    _track_sized(scratch_repo, "results/fig.pdf", 74_000)
    assert forbidden_tracked(scratch_repo) == [f"results/{WORKSPLIT_PDF}"]


def test_pdf_size_is_judged_as_committed(scratch_repo):
    _track_sized(scratch_repo, "results/small.pdf", 10_000)
    _track_sized(scratch_repo, "results/big.pdf", FIGURE_PDF_MAX_BYTES + 1)
    (scratch_repo / "results/small.pdf").write_bytes(b"0" * (FIGURE_PDF_MAX_BYTES + 10))  # not staged
    (scratch_repo / "results/big.pdf").unlink()  # deleted on disk, still in the index
    assert forbidden_tracked(scratch_repo) == ["results/big.pdf"]


def test_gitignore_blocks_worksplit_pdf(scratch_repo):
    assert is_ignored(scratch_repo, WORKSPLIT_PDF)
    assert not is_ignored(scratch_repo, "data/splits.csv")


def test_em_dash_caught_and_deleted_file_skipped(scratch_repo):
    _track(scratch_repo, "bad.md", f"a {EM_DASH} b")
    _track(scratch_repo, "gone.md", "fine")
    (scratch_repo / "gone.md").unlink()  # deleted but not committed
    assert md_with_em_dash(scratch_repo) == ["bad.md"]


# --- line endings ---------------------------------------------------------------------

def _windows_checkout(repo: Path, name: str, data: bytes) -> bytes:
    """Commit data as name, then check it out again as git on Windows would and return the bytes."""
    shutil.copy(ROOT / ".gitattributes", repo / ".gitattributes")
    (repo / name).write_bytes(data)
    _git(repo, "add", "-f", ".gitattributes", name).check_returncode()
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x").check_returncode()
    _git(repo, "config", "core.autocrlf", "true").check_returncode()
    _git(repo, "config", "core.eol", "crlf").check_returncode()
    (repo / name).unlink()
    _git(repo, "checkout", "--", name).check_returncode()
    return (repo / name).read_bytes()


def test_hashed_text_files_check_out_with_lf_on_windows(scratch_repo):
    """Runs record the sha256 of data/splits.csv. A CRLF checkout would change it and fail every check."""
    assert _windows_checkout(scratch_repo, "splits.csv", b"question_id,split\nq1,fit\n") == b"question_id,split\nq1,fit\n"


def test_crlf_text_is_stored_and_checked_out_as_lf(scratch_repo):
    assert _windows_checkout(scratch_repo, "notes.md", b"a\r\nb\r\n") == b"a\nb\n"


def test_binary_files_keep_their_bytes(scratch_repo):
    data = b"PAR1\x00\r\n\x00\x01"
    assert _windows_checkout(scratch_repo, "cache.bin", data) == data


def test_repo_text_files_are_lf_everywhere():
    _require_git(ROOT)
    for path in ("data/splits.csv", "data/audit.csv", "configs/qwen_fp16_test.yaml", "ddk/audit.py"):
        out = _git(ROOT, "check-attr", "eol", "--", path)
        assert out.stdout.decode().strip().endswith("eol: lf"), out.stdout
    index = _git(ROOT, "ls-files", "--eol").stdout.decode().splitlines()
    assert not [line for line in index if line.split()[0] in ("i/crlf", "i/mixed")]


def csvs_with_crlf(root: Path) -> list[str]:
    """Tracked data CSVs whose copy on disk has Windows line endings, which changes their sha256."""
    bad = []
    for name in tracked_files(root):
        path = root / name
        if name.startswith("data/") and name.endswith(".csv") and path.exists():
            if b"\r\n" in path.read_bytes():
                bad.append(name)
    return bad


def test_data_csvs_keep_unix_line_endings():
    _require_git(ROOT)
    bad = csvs_with_crlf(ROOT)
    assert not bad, f"Windows line endings in {bad}, see the Windows note in README.md"


def test_an_old_windows_checkout_is_caught(scratch_repo):
    """The rule does not rewrite files that were checked out before it, so look at the copy on disk."""
    (scratch_repo / "data").mkdir()
    (scratch_repo / "data/splits.csv").write_bytes(b"question_id,split\n")
    _git(scratch_repo, "add", "-f", "data/splits.csv").check_returncode()
    assert csvs_with_crlf(scratch_repo) == []
    (scratch_repo / "data/splits.csv").write_bytes(b"question_id,split\r\n")
    (scratch_repo / "notes.csv").write_bytes(b"not a data file\r\n")
    assert csvs_with_crlf(scratch_repo) == ["data/splits.csv"]


def test_pytest_puts_the_repo_root_on_the_import_path():
    """Tests import scripts/ as a package. Plain `pytest` does not add the working folder to sys.path,
    only `python -m pytest` does, so the config must, or those test modules fail to load."""
    tomllib = pytest.importorskip("tomllib")  # Python 3.11 and later, the project allows 3.10

    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    assert "." in config.get("pythonpath", [])
    import scripts.paper_numbers  # noqa: F401  importable as a package from the root
