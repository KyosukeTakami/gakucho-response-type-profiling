"""02: Build candidate CSV-column <-> JSON-item mapping (spec §5.3).

Matches by (year, subject, booklet, item_index) against the taxonomy — never by
raw column order. Writes machine candidates + an issues list. Ambiguities are
reported, not guessed. (spec §17 step 5)
"""
from __future__ import annotations

import _common as C
import pandas as pd

from lak_response_profiles import io
from lak_response_profiles.item_mapping import (
    build_mapping_for_dataset,
    detect_type_columns,
)
from lak_response_profiles.taxonomy import build_taxonomy


def main() -> None:
    datasets = io.load_config("datasets")
    code_values = io.load_config("code_values")
    taxonomy, _ = build_taxonomy(datasets, code_values)

    all_mapping, all_issues = [], []
    for year, ds in datasets["datasets"].items():
        csv_path = io.resolve(ds["student_csv"])
        if not csv_path.exists():
            continue
        type_cols = detect_type_columns(io.read_csv_header(csv_path))
        mapping, issues = build_mapping_for_dataset(year, type_cols, taxonomy)
        all_mapping.extend(mapping)
        all_issues.extend(issues)

    # Also flag JSON items that have NO matching CSV column (reverse direction).
    mapped_keys = {(m["year"], m["subject"], m["booklet"], m["item_index"])
                   for m in all_mapping}
    tax_items = (taxonomy[["year", "subject", "booklet", "item_index", "item_id",
                           "question_number"]].drop_duplicates())
    for _, r in tax_items.iterrows():
        key = (r["year"], r["subject"], r["booklet"], int(r["item_index"]))
        if key not in mapped_keys:
            all_issues.append({
                "year": r["year"], "csv_column": None, "subject": r["subject"],
                "booklet": r["booklet"], "item_index": int(r["item_index"]),
                "reason": f"JSON item {r['item_id']} ({r['question_number']}) "
                          "has no matching CSV 類型_* column",
            })

    C.OUT_RESTRICTED.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_mapping).to_csv(
        C.OUT_RESTRICTED / "item_mapping_candidates.csv", index=False)
    pd.DataFrame(all_issues).to_csv(
        C.OUT_RESTRICTED / "mapping_issues.csv", index=False)

    summary = (pd.DataFrame(all_mapping)
               .groupby(["year", "subject", "booklet"]).size()
               .reset_index(name="n_mapped") if all_mapping else pd.DataFrame())
    summary.to_csv(C.OUT_RESTRICTED / "item_mapping_summary.csv", index=False)

    print("02_build_item_mapping done.")
    print(f"  mapped columns: {len(all_mapping)}")
    print(f"  issues: {len(all_issues)}")
    for iss in all_issues:
        print(f"  ISSUE [{iss['year']} {iss['subject']} {iss['booklet']}]: "
              f"{iss['reason']}")


if __name__ == "__main__":
    main()
