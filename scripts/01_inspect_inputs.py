"""01: Non-destructive inspection of CSV inputs and answer-key JSON.

Reads inputs read-only. Emits ONLY aggregate/structural summaries (encoding,
shapes, column-role counts, JSON item counts). No row-level micro-data is
printed or written. (spec §17 steps 2-4)
"""
from __future__ import annotations

import _common as C
import pandas as pd

from lak_response_profiles import io
from lak_response_profiles.item_mapping import classify_columns, detect_type_columns
from lak_response_profiles.taxonomy import build_taxonomy


def main() -> None:
    datasets = io.load_config("datasets")
    code_values = io.load_config("code_values")
    C.OUT_RESTRICTED.mkdir(parents=True, exist_ok=True)

    # ---- CSV structure (header only where possible) -----------------------
    csv_rows = []
    role_rows = []
    for year, ds in datasets["datasets"].items():
        csv_path = io.resolve(ds["student_csv"])
        if not csv_path.exists():
            csv_rows.append({"year": year, "status": "MISSING", "path": str(csv_path)})
            continue
        cols = io.read_csv_header(csv_path)
        buckets = classify_columns(cols)
        csv_rows.append({
            "year": year, "western_year": ds["western_year"],
            "n_columns": len(cols), "expected_columns": ds.get("expected_columns"),
            "columns_match_expected": len(cols) == ds.get("expected_columns"),
            "booklet_structure": ds["booklet_structure"],
        })
        for role, names in buckets.items():
            role_rows.append({"year": year, "role": role, "n_columns": len(names)})

    pd.DataFrame(csv_rows).to_csv(
        C.OUT_RESTRICTED / "csv_structure_summary.csv", index=False)
    pd.DataFrame(role_rows).to_csv(
        C.OUT_RESTRICTED / "csv_column_roles.csv", index=False)

    # ---- type-column counts per (year, subject, booklet) ------------------
    tc_rows = []
    for year, ds in datasets["datasets"].items():
        csv_path = io.resolve(ds["student_csv"])
        if not csv_path.exists():
            continue
        for pc in detect_type_columns(io.read_csv_header(csv_path)):
            tc_rows.append({"year": year, "subject": pc.subject,
                            "booklet": pc.booklet or "merged"})
    tc = (pd.DataFrame(tc_rows).value_counts().reset_index(name="n_type_columns")
          if tc_rows else pd.DataFrame())
    tc.to_csv(C.OUT_RESTRICTED / "type_column_counts.csv", index=False)

    # ---- JSON taxonomy summary -------------------------------------------
    taxonomy, errors = build_taxonomy(datasets, code_values)
    if len(taxonomy):
        json_summary = (
            taxonomy.groupby(["year", "subject", "booklet"])
            .agg(n_items=("item_index", "nunique"),
                 n_type_rows=("local_type_id", "size"),
                 n_omission_rows=("is_omitted", "sum"),
                 n_other_rows=("is_other", "sum"))
            .reset_index()
        )
        json_summary.to_csv(
            C.OUT_RESTRICTED / "json_taxonomy_summary.csv", index=False)
        taxonomy.to_parquet(
            C.OUT_RESTRICTED / "item_response_taxonomy.parquet", index=False)

    pd.DataFrame(errors).to_csv(
        C.OUT_RESTRICTED / "json_load_errors.csv", index=False)

    meta = C.run_metadata(
        inputs=[io.resolve(ds["student_csv"])
                for ds in datasets["datasets"].values()],
        configs=[io.CONFIG_DIR / "datasets.yaml", io.CONFIG_DIR / "code_values.yaml"],
    )
    C.write_json(C.OUT_RESTRICTED / "01_inspect_run.json", meta)

    print("01_inspect_inputs done.")
    print(f"  CSVs summarised: {sum(1 for r in csv_rows if 'n_columns' in r)}")
    print(f"  JSON taxonomy rows: {len(taxonomy)}  load errors: {len(errors)}")
    for e in errors:
        print(f"  JSON ERROR: {e['json']} -> {e['error'][:80]}")


if __name__ == "__main__":
    main()
