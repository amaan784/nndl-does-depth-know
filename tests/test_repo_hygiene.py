"""Guards against committing things that must stay out of git."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = (".pdf", ".parquet", ".safetensors", ".pt", ".bin")


def _tracked() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return out.stdout.splitlines()


def test_no_large_or_private_files_tracked():
    bad = [f for f in _tracked() if f.lower().endswith(FORBIDDEN_SUFFIXES)]
    assert not bad, f"tracked files that must stay out of git: {bad}"


def test_worksplit_pdf_is_ignored():
    res = subprocess.run(
        ["git", "check-ignore", "-q", "Does Depth Know_ Detailed Implementation and Paper Plan.pdf"],
        cwd=ROOT,
    )
    assert res.returncode == 0, "work-split PDF is not gitignored"


def test_docs_have_no_em_dashes():
    docs = [f for f in _tracked() if f.endswith(".md")]
    bad = [f for f in docs if "—" in (ROOT / f).read_text(encoding="utf-8")]
    assert not bad, f"em dashes in: {bad}"
