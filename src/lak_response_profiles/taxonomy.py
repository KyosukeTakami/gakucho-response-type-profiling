"""Canonical item / response-type taxonomy from official answer-key JSON (§5.1).

Produces one row per (item, local_type_id). `type_id` is question-LOCAL and is
never treated as cross-question-comparable (§4.1). Omission vs. out-of-taxonomy
is decided from `answer_type` text + config, not hard-coded ids (§4.3).
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from . import io

TAXONOMY_COLUMNS = [
    "year", "school_level", "subject", "booklet", "item_index",
    "question_number", "item_id", "local_type_id", "answer_type",
    "is_correct", "human_response_rate", "is_omitted", "is_other",
    "n_correct_types", "correct_condition", "has_examples", "source_json",
]


def _classify(answer_type: str, type_id: int, code_values: dict) -> tuple[bool, bool]:
    """Return (is_omitted, is_other) using answer_type markers first, then ids."""
    at = str(answer_type)
    is_omitted = any(m in at for m in code_values["omission_answer_type_markers"])
    is_other = any(m in at for m in code_values["other_answer_type_markers"])
    # Fallback to numeric ids only when the text gave no signal.
    if not is_omitted and not is_other:
        if type_id in code_values["omission_type_ids"]:
            is_omitted = True
        elif type_id in code_values["other_type_ids"]:
            is_other = True
    return is_omitted, is_other


def make_item_id(year: str, school_level: str, subject: str,
                 booklet: str | None, item_index: int) -> str:
    """e.g. H30_JHS_LANG_A_01, R4_JHS_SCI_12 (no booklet segment when merged)."""
    parts = [year, school_level, subject]
    if booklet and booklet not in ("merged", ""):
        parts.append(booklet)
    parts.append(f"{item_index:02d}")
    return "_".join(parts)


def parse_answer_key(
    questions: list[dict[str, Any]],
    *,
    year: str,
    school_level: str,
    subject: str,
    booklet: str | None,
    source_json: str,
    code_values: dict,
) -> pd.DataFrame:
    """Flatten one answer-key JSON (list of question objects) into taxonomy rows."""
    rows: list[dict[str, Any]] = []
    for item_index, q in enumerate(questions, start=1):
        answers = q.get("answers", [])
        n_correct = sum(1 for a in answers if a.get("correct") is True)
        item_id = make_item_id(year, school_level, subject, booklet, item_index)
        for a in answers:
            type_id = a.get("type_id")
            is_omitted, is_other = _classify(
                a.get("answer_type", ""), type_id, code_values
            )
            rows.append({
                "year": year,
                "school_level": school_level,
                "subject": subject,
                "booklet": booklet or "merged",
                "item_index": item_index,
                "question_number": q.get("question_number"),
                "item_id": item_id,
                "local_type_id": type_id,
                "answer_type": a.get("answer_type"),
                "is_correct": bool(a.get("correct", False)),
                "human_response_rate": a.get("response_rate_percent"),
                "is_omitted": is_omitted,
                "is_other": is_other,
                "n_correct_types": n_correct,
                "correct_condition": (q.get("correct_condition") or "") != "",
                "has_examples": bool(q.get("correct_examples")
                                     or q.get("incorrect_examples")),
                "source_json": source_json,
            })
    return pd.DataFrame(rows, columns=TAXONOMY_COLUMNS)


def build_taxonomy(datasets_cfg: dict, code_values: dict,
                   years: list[str] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Build the full item taxonomy across all configured datasets.

    Returns (taxonomy_df, load_errors) where load_errors lists any answer-key
    files that could not be parsed (recorded, not raised).
    """
    school_level = datasets_cfg["school_level"]
    frames: list[pd.DataFrame] = []
    errors: list[dict] = []
    target_years = years or list(datasets_cfg["datasets"])
    for year in target_years:
        ds = datasets_cfg["datasets"][year]
        for subject, booklets in ds.get("answer_keys", {}).items():
            for booklet, json_path in booklets.items():
                try:
                    questions = io.load_answer_key(json_path)
                except io.AnswerKeyLoadError as exc:
                    errors.append({"year": year, "subject": subject,
                                   "booklet": booklet, "json": json_path,
                                   "error": str(exc)})
                    continue
                frames.append(parse_answer_key(
                    questions, year=year, school_level=school_level,
                    subject=subject,
                    booklet=None if booklet == "merged" else booklet,
                    source_json=json_path, code_values=code_values,
                ))
    taxonomy = (pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame(columns=TAXONOMY_COLUMNS))
    return taxonomy, errors
