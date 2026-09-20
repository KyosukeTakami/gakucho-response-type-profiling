"""13: Build the data-linkage report (Phase A deliverable, spec §6.1).

Renders AGGREGATE tables only into an internal (secure) HTML report. No
row-level micro-data is included. The report lives under outputs/secure_reports/
(git-ignored), not outputs/public/.
"""
from __future__ import annotations

import html

import _common as C
import pandas as pd

TABLES = [
    ("CSV structure", "csv_structure_summary.csv"),
    ("Column roles (counts only)", "csv_column_roles.csv"),
    ("JSON taxonomy summary", "json_taxonomy_summary.csv"),
    ("Item mapping summary", "item_mapping_summary.csv"),
    ("Mapping issues", "mapping_issues.csv"),
    ("Response-rate alignment (over-tolerance only)", "response_rate_alignment.csv"),
    ("Omission overdispersion (NRM)", "omission_overdispersion.csv"),
    ("Class semantic profiles", "class_semantic_profiles.csv"),
    ("Replication: profile similarity", "replication_profile_similarity.csv"),
    ("Replication: coefficient sign agreement", "replication_sign_agreement.csv"),
    ("Replication: same-score consistency",
     "replication_same_score_consistency.csv"),
]


def _df_to_html(df: pd.DataFrame, max_rows: int = 200) -> str:
    return df.head(max_rows).to_html(index=False, border=0, na_rep="")


def main() -> None:
    parts = ["<!doctype html><meta charset='utf-8'>",
             "<title>Data linkage report (INTERNAL)</title>",
             "<h1>Data linkage report — INTERNAL / RESTRICTED</h1>",
             "<p><b>Do not redistribute.</b> Aggregate summaries only; "
             "contains no row-level micro-data.</p>"]

    for title, fname in TABLES:
        path = C.OUT_RESTRICTED / fname
        parts.append(f"<h2>{html.escape(title)}</h2>")
        if not path.exists():
            parts.append("<p><i>not generated</i></p>")
            continue
        df = pd.read_csv(path)
        if fname == "response_rate_alignment.csv" and "within_tolerance" in df:
            df = df[~df["within_tolerance"]]
            parts.append(f"<p>{len(df)} item(s) over tolerance.</p>")
        parts.append(_df_to_html(df))

    out = C.OUT_SECURE_REPORTS / "data_linkage_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"13_build_reports done -> {out}")


if __name__ == "__main__":
    main()
