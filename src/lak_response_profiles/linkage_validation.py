"""Validate CSV<->JSON linkage by comparing aggregate type-id rates (spec §5.4).

Outputs are AGGREGATE ONLY: per-item type-share percentages and distances. No
row-level data is emitted. Rounding, sampling, pseudonymisation and population
differences mean exact agreement is not expected; items over a tolerance are
listed in mapping_issues rather than auto-corrected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def type_share_from_microdata(
    series: pd.Series, *, min_cell_size: int = 0
) -> pd.DataFrame:
    """Aggregate one 類型_* column into per-type_id shares (percent).

    Returns columns: local_type_id, n, share_percent. Blank/NA cells are
    dropped from the denominator (treated as not-administered/missing).
    """
    vals = pd.to_numeric(series, errors="coerce").dropna().astype(int)
    counts = vals.value_counts().sort_index()
    total = int(counts.sum())
    df = pd.DataFrame({
        "local_type_id": counts.index.astype(int),
        "n": counts.to_numpy(),
    })
    df["share_percent"] = 100.0 * df["n"] / total if total else np.nan
    if min_cell_size:
        df = df[df["n"] >= min_cell_size]
    return df.reset_index(drop=True)


def align_item(
    micro: pd.DataFrame,       # from type_share_from_microdata
    json_types: pd.DataFrame,  # taxonomy rows for one item_id
) -> pd.DataFrame:
    """Join micro-data shares to JSON response_rate_percent per local_type_id."""
    j = json_types[["local_type_id", "human_response_rate", "is_correct",
                    "is_omitted", "is_other"]].copy()
    j["local_type_id"] = j["local_type_id"].astype(int)
    merged = j.merge(micro, on="local_type_id", how="outer")
    merged["share_percent"] = merged["share_percent"].fillna(0.0)
    merged["human_response_rate"] = merged["human_response_rate"].astype(float)
    merged["abs_diff"] = (merged["share_percent"]
                          - merged["human_response_rate"]).abs()
    return merged.sort_values("local_type_id").reset_index(drop=True)


def item_alignment_summary(aligned: pd.DataFrame, *, tolerance: float = 2.0) -> dict:
    """Per-item distance metrics between micro shares and JSON rates."""
    max_diff = float(aligned["abs_diff"].max())
    l1 = float(aligned["abs_diff"].sum())
    only_in_micro = aligned[aligned["human_response_rate"].isna()]["local_type_id"]
    only_in_json = aligned[aligned["n"].isna()]["local_type_id"]
    return {
        "n_types_json": int(aligned["human_response_rate"].notna().sum()),
        "n_types_micro": int(aligned["n"].notna().sum()),
        "max_abs_diff": round(max_diff, 3),
        "l1_distance": round(l1, 3),
        "within_tolerance": bool(max_diff <= tolerance),
        "type_ids_only_in_micro": list(only_in_micro.dropna().astype(int)),
        "type_ids_only_in_json": list(only_in_json.dropna().astype(int)),
    }


#: 正誤_* column coding (confirmed from H30/R4 crosstabs against 類型_*):
#: 0 = 無回答 (omission), 1 = 正答 (correct), 2 = 誤答 (incorrect).
CORRECT_CODE = 1


def check_correct_reconstruction(
    type_series: pd.Series,
    correct_series: pd.Series,
    json_types: pd.DataFrame,
) -> dict:
    """Cross-check: does correctness reconstructed from type_id match the
    original 正誤_* column? (spec §6.1 step 8). Aggregate agreement only.

    正誤_* is a 3-value code (0=omission, 1=correct, 2=incorrect), NOT binary;
    "correct" is 正誤==1. Reconstructed correctness comes from the JSON
    `correct` flag for the observed local_type_id.
    """
    correct_map = (json_types.assign(local_type_id=lambda d:
                                      d["local_type_id"].astype(int))
                   .set_index("local_type_id")["is_correct"].to_dict())
    tv = pd.to_numeric(type_series, errors="coerce")
    cv = pd.to_numeric(correct_series, errors="coerce")
    mask = tv.notna() & cv.notna()
    if not mask.any():
        return {"n_compared": 0, "agreement_rate": np.nan}
    reconstructed = tv[mask].astype(int).map(correct_map)
    original_correct = cv[mask].astype(int) == CORRECT_CODE
    valid = reconstructed.notna()
    n = int(valid.sum())
    agree = int((reconstructed[valid].astype(bool).to_numpy()
                 == original_correct[valid].to_numpy()).sum())
    return {
        "n_compared": n,
        "agreement_rate": round(agree / n, 4) if n else np.nan,
        "n_type_ids_without_correct_flag": int((~valid).sum()),
    }
