"""18: Release audit — scan the WHOLE repository tree for anything that looks
like restricted micro-data before it is pushed to a public remote.

Complements 12_privacy_audit.py (which only checks outputs/public/). Fails with
a non-zero exit on any violation. Prints file names and reasons only — never
file contents.

Checks
  1. Forbidden directories/files must not exist in the tree (or, when the tree
     is a git repository, must not be tracked).
  2. No .parquet / .xlsx / .xls anywhere (intermediate tables, variable
     dictionaries).
  3. Any CSV outside data/synthetic/ whose header contains a 類型_ or 正誤_
     column is a per-student response matrix -> violation.
  4. Any CSV outside the allow-list with more than MAX_ROWS rows -> violation
     (aggregates are small; micro-data is not).
  5. outputs/public/ passes the cell-size / identifier audit.
  6. Tracked files larger than MAX_FILE_MB are reported as warnings.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import _common as C

from lak_response_profiles.privacy import audit_public_dir

ROOT = C.REPO_ROOT
FORBIDDEN = [
    "data/students", "data/schools", "data/secure", "data/raw_restricted",
    "data/processed_restricted", "paper", "HANDOFF.md",
    "NEEDS_USER_CONFIRMATION.md", "CLAUDE.md",
]
FORBIDDEN_SUFFIXES = {".parquet", ".xlsx", ".xls"}
CSV_ALLOW_DIRS = ("data/synthetic", "data/mappings", "outputs/public/tables")
MAX_ROWS = 5000          # largest legitimate aggregate table is < 1000 rows
MAX_FILE_MB = 5.0
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}


def tracked_files() -> list[Path] | None:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                             capture_output=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return [ROOT / p for p in out.decode("utf-8").split("\0") if p]


def all_files() -> list[Path]:
    files = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            files.append(p)
    return files


def main() -> int:
    tracked = tracked_files()
    files = tracked if tracked is not None else all_files()
    mode = "git-tracked files" if tracked is not None else "working tree"
    violations: list[str] = []
    warnings: list[str] = []

    for rel in FORBIDDEN:
        p = ROOT / rel
        if tracked is not None:
            if any(f == p or p in f.parents for f in files):
                violations.append(f"{rel}: forbidden path is git-tracked")
        elif p.exists():
            violations.append(f"{rel}: forbidden path present in tree")

    for f in files:
        rel = f.relative_to(ROOT)
        rel_s = rel.as_posix()
        if f.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"{rel_s}: forbidden file type {f.suffix}")
            continue
        if f.suffix.lower() == ".csv":
            allowed = rel_s.startswith(CSV_ALLOW_DIRS)
            try:
                with open(f, "rb") as fh:
                    header = fh.readline()
                    n_rows = sum(1 for _ in fh)
            except OSError as exc:
                violations.append(f"{rel_s}: unreadable ({exc})")
                continue
            try:
                header_txt = header.decode("utf-8")
            except UnicodeDecodeError:
                header_txt = header.decode("cp932", errors="replace")
            has_micro_cols = ("類型_" in header_txt) or ("正誤_" in header_txt)
            if has_micro_cols and not rel_s.startswith("data/synthetic"):
                violations.append(f"{rel_s}: header has per-student 類型_/正誤_ columns")
            if not allowed:
                violations.append(f"{rel_s}: CSV outside the allow-list {CSV_ALLOW_DIRS}")
            if n_rows > MAX_ROWS:
                violations.append(f"{rel_s}: {n_rows} rows > {MAX_ROWS} (not an aggregate)")
        size_mb = f.stat().st_size / 1e6
        if size_mb > MAX_FILE_MB:
            warnings.append(f"{rel_s}: {size_mb:.1f} MB")

    for v in audit_public_dir(ROOT / "outputs" / "public"):
        violations.append(f"outputs/public/{v}")

    print(f"Release audit over {len(files)} {mode}.")
    for w in warnings:
        print(f"  warning: large file {w}")
    if violations:
        print(f"RELEASE AUDIT FAILED: {len(violations)} violation(s)")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("Release audit passed: no restricted-data signatures found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
