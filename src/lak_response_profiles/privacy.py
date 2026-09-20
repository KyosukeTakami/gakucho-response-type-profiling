"""Disclosure control (spec §9).

Central guardrails so no restricted micro-data reaches a public output:
- small-cell suppression,
- percentage rounding,
- a public-output auditor.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import load_config


def privacy_config() -> dict:
    return load_config("privacy")


def suppress_small_cells(
    counts: pd.Series | pd.DataFrame,
    *,
    min_cell_size: int | None = None,
    fill: object = None,
) -> pd.Series | pd.DataFrame:
    """Replace any count below the minimum cell size with `fill` (default NA).

    Operates on aggregate counts only — never on row-level data.
    """
    if min_cell_size is None:
        min_cell_size = privacy_config()["minimum_cell_size"]
    return counts.where(counts >= min_cell_size, other=fill)


def round_percentages(
    values: pd.Series | pd.DataFrame, *, decimals: int | None = None
):
    if decimals is None:
        decimals = privacy_config()["round_percentages_to"]
    return values.round(decimals)


def assert_aggregate_only(df: pd.DataFrame, *, min_group_n: int | None = None) -> None:
    """Guard used before writing a table to outputs/public/.

    Requires an integer count column named 'n' (or 'count') and verifies every
    reported group meets the minimum cell size. Raises if any cell is too small.
    """
    if min_group_n is None:
        min_group_n = privacy_config()["minimum_cell_size"]
    count_col = next((c for c in ("n", "count", "N") if c in df.columns), None)
    if count_col is None:
        raise ValueError(
            "Public tables must carry a group-size column ('n'/'count') so cell "
            "sizes can be audited."
        )
    small = df[df[count_col].astype(float) < min_group_n]
    if len(small):
        raise ValueError(
            f"{len(small)} cell(s) below minimum size {min_group_n}; suppress "
            "before publishing."
        )


def audit_public_dir(public_dir: str | Path) -> list[str]:
    """Scan a public output directory for likely disclosure violations.

    Heuristic auditor (spec §9): flags any CSV whose smallest 'n'/'count' is
    below the minimum cell size, and any file that looks like a per-student
    long/wide table. Returns a list of human-readable violation strings
    (empty == clean). Never prints file *contents*.
    """
    cfg = privacy_config()
    min_n = cfg["minimum_cell_size"]
    violations: list[str] = []
    public_dir = Path(public_dir)
    for path in sorted(public_dir.rglob("*.csv")):
        rel = path.relative_to(public_dir)
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the audit
            violations.append(f"{rel}: unreadable ({exc})")
            continue
        lowered = {c.lower() for c in df.columns}
        if lowered & {"internal_student_id", "student_id", "row_id"}:
            violations.append(f"{rel}: contains a student-identifier column")
        count_col = next((c for c in ("n", "count", "N") if c in df.columns), None)
        if count_col is not None:
            mn = pd.to_numeric(df[count_col], errors="coerce").min()
            if pd.notna(mn) and mn < min_n:
                violations.append(
                    f"{rel}: minimum cell size {mn:g} < {min_n}"
                )
    return violations
