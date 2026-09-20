"""Detect 類型_* / 正誤_* columns and build candidate CSV<->JSON item mapping.

Mapping is by (year, subject, booklet, item_index) — NOT by raw column order
across the whole file (spec §5.3). Ambiguities are reported, never guessed.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd

# Column group token -> canonical subject code. Tokens are NFKC-normalised
# first (full-width Ａ/Ｂ -> A/B) and '理科' is treated as '理'.
_SUBJECT_BY_CHAR = {"国": "LANG", "数": "MATH", "理": "SCI"}

_TYPE_RE = re.compile(r"^類型_(?P<grp>.+?)_(?P<idx>\d+)$")
_CORRECT_RE = re.compile(r"^正誤_(?P<grp>.+?)_(?P<idx>\d+)$")


@dataclass(frozen=True)
class ParsedColumn:
    raw: str
    subject: str          # LANG / MATH / SCI
    booklet: str | None   # 'A' / 'B' / None (merged)
    item_index: int


def _normalize(token: str) -> str:
    return unicodedata.normalize("NFKC", token).strip()


def parse_group(token: str) -> tuple[str, str | None]:
    """('国Ａ' | '理科' | '国') -> (subject_code, booklet|None). Raises on unknown."""
    t = _normalize(token).replace("理科", "理")
    subject_char = t[0]
    if subject_char not in _SUBJECT_BY_CHAR:
        raise ValueError(f"unrecognised subject token: {token!r}")
    subject = _SUBJECT_BY_CHAR[subject_char]
    rest = t[1:].strip()
    booklet = rest if rest in ("A", "B") else None
    return subject, booklet


def _parse_columns(columns: list[str], regex: re.Pattern) -> list[ParsedColumn]:
    out: list[ParsedColumn] = []
    for c in columns:
        m = regex.match(c.strip().strip('"'))
        if not m:
            continue
        subject, booklet = parse_group(m.group("grp"))
        out.append(ParsedColumn(raw=c, subject=subject, booklet=booklet,
                                item_index=int(m.group("idx"))))
    return out


def detect_type_columns(columns: list[str]) -> list[ParsedColumn]:
    return _parse_columns(columns, _TYPE_RE)


def detect_correct_columns(columns: list[str]) -> list[ParsedColumn]:
    return _parse_columns(columns, _CORRECT_RE)


def classify_columns(columns: list[str]) -> dict[str, list[str]]:
    """Group raw column names by role for the inspection report (no data read)."""
    buckets: dict[str, list[str]] = {
        "type": [], "correct": [], "score_count": [], "score_rate": [],
        "ability_band": [], "student_questionnaire": [],
        "school_questionnaire": [], "meta": [], "other": [],
    }
    for c in columns:
        s = c.strip().strip('"')
        if s.startswith("類型_"):
            buckets["type"].append(c)
        elif s.startswith("正誤_"):
            buckets["correct"].append(c)
        elif s.startswith("正答数_"):
            buckets["score_count"].append(c)
        elif s.startswith("正答率_"):
            buckets["score_rate"].append(c)
        elif s.startswith("学力層_"):
            buckets["ability_band"].append(c)
        elif s.startswith("生徒質問紙"):
            buckets["student_questionnaire"].append(c)
        elif s.startswith("学校質問紙"):
            buckets["school_questionnaire"].append(c)
        elif s in ("実施年", "地域規模", "性別"):
            buckets["meta"].append(c)
        else:
            buckets["other"].append(c)
    return buckets


def load_confirmed_mapping() -> pd.DataFrame:
    """Load the analysis-ready CSV<->JSON item mapping (spec §5.3).

    Reads the validated machine candidates, applies the overrides and
    exclusions recorded in config/item_mapping.yaml, and returns one row per
    linkable 類型_* column with columns:
    year, csv_column, subject, booklet, item_index, item_id, question_number,
    n_json_types, mapping_provisional.
    """
    from . import io  # local import to avoid a cycle at module load

    cfg = io.load_config("item_mapping")
    cand = pd.read_csv(io.resolve(cfg["base_candidates_csv"]))
    cand["mapping_provisional"] = False

    for year, subjects in (cfg.get("overrides") or {}).items():
        for subject, cols in subjects.items():
            for csv_column, ov in cols.items():
                sel = (cand["year"] == year) & (cand["csv_column"] == csv_column)
                if sel.any():
                    cand.loc[sel, ["item_id", "question_number"]] = (
                        ov["item_id"], ov["question_number"])
                    cand.loc[sel, "mapping_provisional"] = True
                else:  # column was unmatched in the candidates -> append
                    cand = pd.concat([cand, pd.DataFrame([{
                        "year": year, "csv_column": csv_column,
                        "subject": subject, "booklet": "merged",
                        "item_index": int(csv_column.rsplit("_", 1)[-1]),
                        "item_id": ov["item_id"],
                        "question_number": ov["question_number"],
                        "n_json_types": pd.NA, "mapping_provisional": True,
                    }])], ignore_index=True)

    for exc in cfg.get("exclusions") or []:
        cand = cand[~((cand["year"] == exc["year"])
                      & (cand["subject"] == exc["subject"]))]

    dropped = set(cfg.get("unmatched_json_items") or [])
    cand = cand[~cand["item_id"].isin(dropped)]
    return cand.reset_index(drop=True)


def build_mapping_for_dataset(
    year: str,
    type_columns: list[ParsedColumn],
    taxonomy: pd.DataFrame,
) -> tuple[list[dict], list[dict]]:
    """Match each 類型_* column to a taxonomy item_id by (subject, booklet,
    item_index). Returns (mapping_rows, issues)."""
    mapping: list[dict] = []
    issues: list[dict] = []
    tax_year = taxonomy[taxonomy["year"] == year]
    # item_id per (subject, booklet, item_index) — one taxonomy item = many type rows
    item_lookup = (
        tax_year.groupby(["subject", "booklet", "item_index"])
        .agg(item_id=("item_id", "first"),
             question_number=("question_number", "first"),
             n_types=("local_type_id", "nunique"))
        .reset_index()
    )
    for pc in sorted(type_columns, key=lambda p: (p.subject, p.booklet or "", p.item_index)):
        book = pc.booklet or "merged"
        match = item_lookup[
            (item_lookup["subject"] == pc.subject)
            & (item_lookup["booklet"] == book)
            & (item_lookup["item_index"] == pc.item_index)
        ]
        if len(match) == 1:
            row = match.iloc[0]
            mapping.append({
                "year": year, "csv_column": pc.raw, "subject": pc.subject,
                "booklet": book, "item_index": pc.item_index,
                "item_id": row["item_id"],
                "question_number": row["question_number"],
                "n_json_types": int(row["n_types"]),
            })
        else:
            issues.append({
                "year": year, "csv_column": pc.raw, "subject": pc.subject,
                "booklet": book, "item_index": pc.item_index,
                "reason": ("no matching JSON item"
                           if len(match) == 0 else "ambiguous (multiple matches)"),
            })
    return mapping, issues
