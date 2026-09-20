"""Build the secure long-form response table and per-student table (spec §5.2).

PRIVACY: every output written here lands in data/secure/ (git-forbidden).
Nothing in this module prints row-level data; diagnostics are aggregates only.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, item_mapping

SECURE_DIR = io.REPO_ROOT / "data" / "secure"

#: canonical subject code -> subject char used in score/band column names
_SUBJECT_CHAR = {"LANG": "国", "MATH": "数", "SCI": "理"}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def _find_score_columns(columns: list[str], subject: str) -> list[str]:
    """Total-score (正答数) columns for a subject: 正答数_国A + 正答数_国B for
    split years, 正答数_国 for merged. Excludes 領域/観点/形式 sub-scores.
    Handles full-width Ａ/Ｂ and H27 理/理Ａ/理Ｂ (理 = combined booklet).
    R7 science uses rotated booklets (正答数_理_共通公開 etc.) — excluded, since
    R7 SCI is not linkable anyway."""
    char = _SUBJECT_CHAR[subject]
    out = []
    for c in columns:
        n = _norm(c)
        if not n.startswith("正答数_" + char):
            continue
        rest = n[len("正答数_" + char):]
        # keep '' (merged), 'A'/'B' (split), and H27 '科' variants; drop
        # sub-scores ('_領域1'...) and R7 rotated-part scores ('_共通公開'...)
        if rest in ("", "A", "B"):
            out.append(c)
    # H27 science: 正答数_理 (combined) exists alongside 理Ａ/理Ｂ; prefer 理 alone.
    if subject == "SCI":
        merged_only = [c for c in out if _norm(c) == "正答数_理"]
        if merged_only:
            return merged_only
    return out


def _ability_band_column(columns: list[str], subject: str) -> str | None:
    """学力層 column for the subject-level band. Prefers the merged-booklet
    band (学力層_理科 / 学力層_理); for split years without a merged band
    (LANG/MATH), returns None (bands are per booklet there)."""
    char = _SUBJECT_CHAR[subject]
    cands = [c for c in columns if _norm(c).startswith("学力層_" + char)]
    for c in cands:
        if _norm(c) in (f"学力層_{char}", f"学力層_{char}科"):
            return c
    return None


# --------------------------------------------------------------------------- #
# Pseudo school id
# --------------------------------------------------------------------------- #
def pseudo_school_id(df: pd.DataFrame, year: str) -> pd.Series:
    """Proxy school identifier: students carrying an identical school-
    questionnaire response vector (plus 地域規模) are assigned one cluster.

    The micro-data has NO explicit school id; the school questionnaire is
    school-level, so its full response vector is constant within a school and
    (with ~80-110 items) near-unique across schools. Distinct schools with
    identical vectors would merge — a conservative direction for privacy and
    an acknowledged approximation for multilevel models (documented in
    docs/ETHICS_PRIVACY.md)."""
    school_cols = [c for c in df.columns
                   if c.startswith(("学校質問紙回答", "学校質問回答"))]
    if not school_cols:
        return pd.Series(pd.NA, index=df.index, dtype="string")
    key = df[school_cols].fillna("").astype(str).agg("|".join, axis=1)
    key = df["地域規模"].astype(str).str.cat(key, sep="|")
    codes, _ = pd.factorize(key)
    return pd.Series([f"{year}_S{c:05d}" for c in codes], index=df.index,
                     dtype="string")


# --------------------------------------------------------------------------- #
# Questionnaire scales
# --------------------------------------------------------------------------- #
def _apply_coding(series: pd.Series, coding: dict) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce")
    v = v.where(v.isin(coding["valid"]))
    hi = max(coding["valid"]) + 1  # '5-v' / '7-v' / '4-v' all = (max+1) - v
    return hi - v


def build_scale_scores(df: pd.DataFrame, year: str) -> pd.DataFrame:
    """Score all configured questionnaire scales for one year.

    Returns a DataFrame (index aligned with df) of scale scores; each scale is
    the mean of its scored items, requiring `minimum_valid_items` non-missing.
    """
    cfg = io.load_config("questionnaire_scales")
    codings = cfg["codings"]
    min_valid = int(cfg.get("minimum_valid_items", 1))
    out = {}
    for scale, spec in cfg["scales"].items():
        items, coding_name = [], spec.get("coding", "likert4")
        if year in (spec.get("items") or {}):
            items = spec["items"][year]
        variant = (spec.get("variants") or {}).get(year)
        if variant:
            items, coding_name = variant["items"], variant.get("coding",
                                                               coding_name)
        items = [c for c in items if c in df.columns]
        if not items:
            continue
        coding = codings[coding_name]
        scored = pd.concat([_apply_coding(df[c], coding) for c in items],
                           axis=1)
        valid = scored.notna().sum(axis=1)
        vals = scored.mean(axis=1).where(valid >= min(min_valid, len(items)))
        out[f"q_{scale}"] = vals
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# Main builder
# --------------------------------------------------------------------------- #
def build_year(year: str, *, write: bool = True) -> dict:
    """Build data/secure/responses_long_{year}.parquet and
    data/secure/students_{year}.parquet. Returns aggregate diagnostics only."""
    datasets = io.load_config("datasets")
    ds = datasets["datasets"][year]
    mapping = item_mapping.load_confirmed_mapping()
    mapping = mapping[mapping["year"] == year]
    taxonomy = pd.read_parquet(
        io.REPO_ROOT / "outputs/restricted/tables/item_response_taxonomy.parquet")

    header = io.read_csv_header(ds["student_csv"])
    raw_by_clean = {}
    raw_header = pd.read_csv(io.resolve(ds["student_csv"]),
                             encoding=io.CSV_ENCODING, nrows=0).columns
    for rc in raw_header:
        raw_by_clean[io.strip_quotes(rc)] = rc

    type_cols = mapping["csv_column"].tolist()
    correct_cols = [c.replace("類型_", "正誤_") for c in type_cols]
    correct_cols = [c for c in correct_cols if c in raw_by_clean]
    meta_cols = [c for c in ("実施年", "地域規模", "性別") if c in raw_by_clean]
    score_cols, band_cols = [], []
    for subj in ("LANG", "MATH", "SCI"):
        score_cols += _find_score_columns(header, subj)
        b = _ability_band_column(header, subj)
        if b:
            band_cols.append(b)
    q_cols = [c for c in header
              if c.startswith(("生徒質問紙回答", "生徒質問回答",
                               "国語・生徒質問", "数学・生徒質問", "理科・生徒質問"))]
    school_q_cols = [c for c in header
                     if c.startswith(("学校質問紙回答", "学校質問回答"))]

    use = (meta_cols + type_cols + correct_cols + score_cols + band_cols
           + q_cols + school_q_cols)
    use_raw = [raw_by_clean[c] for c in dict.fromkeys(use) if c in raw_by_clean]
    df = pd.read_csv(io.resolve(ds["student_csv"]), encoding=io.CSV_ENCODING,
                     dtype=str, usecols=use_raw)
    df = io.clean_columns(df)
    n_students = len(df)
    sid = pd.Series([f"{year}_{i:06d}" for i in range(n_students)],
                    dtype="string")
    df.index = sid
    df.index.name = "internal_student_id"

    # ---- per-student table ------------------------------------------------ #
    students = pd.DataFrame(index=df.index)
    students["year"] = year
    students["sex"] = pd.to_numeric(df.get("性別"), errors="coerce")
    students["region_size"] = pd.to_numeric(df.get("地域規模"), errors="coerce")
    students["school_pseudo_id"] = pseudo_school_id(df, year)
    for subj in ("LANG", "MATH", "SCI"):
        cols = [c for c in _find_score_columns(header, subj) if c in df.columns]
        if cols:
            vals = df[cols].apply(pd.to_numeric, errors="coerce")
            students[f"official_score_{subj}"] = vals.sum(
                axis=1, min_count=len(cols))
        b = _ability_band_column(header, subj)
        if b and b in df.columns:
            students[f"ability_band_{subj}"] = pd.to_numeric(
                df[b], errors="coerce")
    scales = build_scale_scores(df, year)
    students = students.join(scales)

    # ---- long response table --------------------------------------------- #
    tax_year = taxonomy[taxonomy["year"] == year]
    tax_idx = tax_year.set_index(["item_id", "local_type_id"])
    frames = []
    for _, mrow in mapping.iterrows():
        tcol = mrow["csv_column"]
        if tcol not in df.columns:
            continue
        tv = pd.to_numeric(df[tcol], errors="coerce")
        mask = tv.notna()
        if not mask.any():
            continue
        sub = pd.DataFrame({
            "internal_student_id": df.index[mask],
            "local_type_id": tv[mask].astype(np.int16),
        })
        sub["item_id"] = mrow["item_id"]
        sub["subject"] = mrow["subject"]
        sub["booklet"] = mrow["booklet"]
        sub["item_index"] = np.int16(mrow["item_index"])
        ccol = tcol.replace("類型_", "正誤_")
        if ccol in df.columns:
            cv = pd.to_numeric(df[ccol], errors="coerce")[mask]
            sub["is_correct_original"] = (cv == 1).astype("boolean")
            sub.loc[cv.isna().to_numpy(), "is_correct_original"] = pd.NA
        else:
            sub["is_correct_original"] = pd.NA
        frames.append(sub)
    long = pd.concat(frames, ignore_index=True)
    long["year"] = year

    # join taxonomy attributes per (item_id, local_type_id)
    attrs = tax_idx[["is_correct", "is_omitted", "is_other"]]
    joined = long.join(attrs, on=["item_id", "local_type_id"])
    unmatched_types = int(joined["is_correct"].isna().sum())
    joined["is_correct_from_type"] = joined["is_correct"].astype("boolean")
    joined = joined.drop(columns=["is_correct"])
    for c in ("is_omitted", "is_other"):
        joined[c] = joined[c].fillna(False).astype(bool)

    # per-student per-subject aggregates derived from types
    agg = (joined.assign(
        correct=joined["is_correct_from_type"].fillna(False).astype(bool))
        .groupby(["internal_student_id", "subject"])
        .agg(n_items=("item_id", "size"),
             n_correct=("correct", "sum"),
             n_omitted=("is_omitted", "sum"),
             n_other=("is_other", "sum")))
    wide_agg = agg.unstack("subject")
    wide_agg.columns = [f"{a}_{s}" for a, s in wide_agg.columns]
    students = students.join(wide_agg)

    diagnostics = {
        "year": year,
        "n_students": n_students,
        "n_type_columns_linked": int(len(frames)),
        "n_long_rows": int(len(joined)),
        "n_rows_with_unmatched_type_id": unmatched_types,
        "n_pseudo_schools": int(students["school_pseudo_id"].nunique()),
        "median_pseudo_school_size": float(
            students.groupby("school_pseudo_id").size().median()),
        "scale_columns": [c for c in students.columns if c.startswith("q_")],
        "corr_official_vs_type_score": {},
    }
    for subj in ("LANG", "MATH", "SCI"):
        a, b = f"official_score_{subj}", f"n_correct_{subj}"
        if a in students and b in students:
            v = students[[a, b]].dropna()
            if len(v):
                diagnostics["corr_official_vs_type_score"][subj] = round(
                    float(v[a].corr(v[b])), 4)

    if write:
        SECURE_DIR.mkdir(parents=True, exist_ok=True)
        joined.to_parquet(SECURE_DIR / f"responses_long_{year}.parquet",
                          index=False)
        students.reset_index().to_parquet(
            SECURE_DIR / f"students_{year}.parquet", index=False)
    return diagnostics


def load_long(year: str) -> pd.DataFrame:
    return pd.read_parquet(SECURE_DIR / f"responses_long_{year}.parquet")


def load_students(year: str) -> pd.DataFrame:
    return pd.read_parquet(SECURE_DIR / f"students_{year}.parquet")


def wide_types(year: str, subject: str) -> pd.DataFrame:
    """Students x items matrix of local_type_id (NaN = not administered)."""
    long = load_long(year)
    sub = long[long["subject"] == subject]
    return sub.pivot_table(index="internal_student_id", columns="item_id",
                           values="local_type_id", aggfunc="first")
