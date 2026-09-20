"""03: Validate linkage by comparing micro-data type shares to JSON rates (§5.4).

Reads restricted micro-data but emits ONLY aggregates: per-item distance metrics
and a correctness-reconstruction check. Items over tolerance go to
response_rate_alignment.csv / mapping_issues, never auto-corrected. (§17 step 6)

Aggregate type-share rows are additionally small-cell suppressed before any
per-type detail is written.
"""
from __future__ import annotations

import _common as C
import pandas as pd

from lak_response_profiles import io
from lak_response_profiles.item_mapping import detect_correct_columns
from lak_response_profiles.linkage_validation import (
    align_item,
    check_correct_reconstruction,
    item_alignment_summary,
    type_share_from_microdata,
)
from lak_response_profiles.taxonomy import build_taxonomy


def main() -> None:
    datasets = io.load_config("datasets")
    code_values = io.load_config("code_values")
    analysis = io.load_config("analysis")
    privacy = io.load_config("privacy")
    tolerance = analysis["linkage"]["response_rate_tolerance"]
    min_cell = privacy["minimum_cell_size"]

    taxonomy, _ = build_taxonomy(datasets, code_values)
    mapping = pd.read_csv(C.OUT_RESTRICTED / "item_mapping_candidates.csv")

    summary_rows: list[dict] = []
    recon_rows: list[dict] = []

    for year, ds in datasets["datasets"].items():
        year_map = mapping[mapping["year"] == year]
        if not len(year_map):
            continue
        csv_path = io.resolve(ds["student_csv"])
        if not csv_path.exists():
            continue
        df = io.clean_columns(io.read_student_csv(csv_path))  # RESTRICTED
        correct_cols = {(pc.subject, pc.booklet or "merged", pc.item_index): pc.raw
                        for pc in detect_correct_columns(list(df.columns))}

        for _, m in year_map.iterrows():
            col = io.strip_quotes(m["csv_column"])
            if col not in df.columns:
                continue
            item_tax = taxonomy[taxonomy["item_id"] == m["item_id"]]
            micro = type_share_from_microdata(df[col], min_cell_size=min_cell)
            aligned = align_item(micro, item_tax)
            s = item_alignment_summary(aligned, tolerance=tolerance)
            s.update({"year": year, "item_id": m["item_id"],
                      "csv_column": m["csv_column"],
                      "question_number": m["question_number"]})
            summary_rows.append(s)

            key = (m["subject"], m["booklet"], int(m["item_index"]))
            if key in correct_cols:
                r = check_correct_reconstruction(
                    df[col], df[correct_cols[key]], item_tax)
                r.update({"year": year, "item_id": m["item_id"]})
                recon_rows.append(r)

    align_df = pd.DataFrame(summary_rows)
    align_df.to_csv(C.OUT_RESTRICTED / "response_rate_alignment.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(
        C.OUT_RESTRICTED / "correct_reconstruction.csv", index=False)

    # Append over-tolerance items to the mapping issues file.
    if len(align_df):
        bad = align_df[~align_df["within_tolerance"]]
        issues_path = C.OUT_RESTRICTED / "mapping_issues.csv"
        prior = pd.read_csv(issues_path) if issues_path.exists() else pd.DataFrame()
        extra = pd.DataFrame([{
            "year": r["year"], "csv_column": r["csv_column"],
            "subject": None, "booklet": None,
            "item_index": None,
            "reason": f"response-rate misalignment: max_abs_diff="
                      f"{r['max_abs_diff']} > tol {tolerance} "
                      f"({r['item_id']} {r['question_number']})",
        } for _, r in bad.iterrows()])
        pd.concat([prior, extra], ignore_index=True).to_csv(issues_path, index=False)

    print("03_validate_linkage done.")
    if len(align_df):
        n_ok = int(align_df["within_tolerance"].sum())
        print(f"  items checked: {len(align_df)}  within tol({tolerance}pp): "
              f"{n_ok}  over: {len(align_df) - n_ok}")
        print(f"  median max_abs_diff: {align_df['max_abs_diff'].median():.3f} pp")
    if recon_rows:
        rd = pd.DataFrame(recon_rows)
        print(f"  type->correct agreement (mean): "
              f"{rd['agreement_rate'].mean():.4f}")


if __name__ == "__main__":
    main()
