#!/usr/bin/env python3
"""Build the secure long-form student response tables (spec §5.2, script 04).

Writes data/secure/responses_long_{year}.parquet and students_{year}.parquet
(git-forbidden). Prints AGGREGATE diagnostics only — never row-level data.
"""
from _common import REPO_ROOT, OUT_RESTRICTED, run_metadata, write_json  # noqa: F401

from lak_response_profiles import io, preprocessing

YEARS = ["H27", "H30", "R4", "R7"]


def main() -> None:
    diags = []
    for year in YEARS:
        d = preprocessing.build_year(year)
        diags.append(d)
        print(f"[{year}] students={d['n_students']} linked_cols="
              f"{d['n_type_columns_linked']} long_rows={d['n_long_rows']} "
              f"unmatched_type_rows={d['n_rows_with_unmatched_type_id']} "
              f"pseudo_schools={d['n_pseudo_schools']} "
              f"(median size {d['median_pseudo_school_size']:.0f}) "
              f"score_corr={d['corr_official_vs_type_score']}")
    meta = run_metadata(
        inputs=[io.resolve(io.load_config('datasets')['datasets'][y]['student_csv'])
                for y in YEARS],
        configs=[io.CONFIG_DIR / "datasets.yaml", io.CONFIG_DIR / "item_mapping.yaml",
                 io.CONFIG_DIR / "questionnaire_scales.yaml"])
    write_json(OUT_RESTRICTED / "04_build_secure_long_table_run.json",
               {"diagnostics": diags, "meta": meta})


if __name__ == "__main__":
    main()
