#!/usr/bin/env python3
"""Same-score, different-profile analysis — central analysis (spec §6.5).

Per (year, subject), exact-score strata; within strata compare each
response-type LCA profile against the rest on:
  - 2PL theta (check: profiles should NOT be a mere ability re-sort),
  - objective semantic features (omission / partial credit / distractor /
    out-of-taxonomy / condition satisfaction),
  - questionnaire scales (subject-relevant + general).
Cluster bootstrap (pseudo-school) CIs; Benjamini-Hochberg within unit.
Also writes the profile-mix-by-score-band table (small cells suppressed).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (io, matching as mt, preprocessing as pp,
                                   semantic_coding as sc)

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]

GENERAL_SCALES = ["q_self_efficacy", "q_goal_orientation", "q_planned_study",
                  "q_study_time_weekday", "q_reading_time",
                  "q_school_enjoyment"]
SUBJECT_SCALES = {
    "MATH": ["q_math_like", "q_math_value", "q_math_understand",
             "q_math_persist", "q_effort_descriptive_math",
             "q_time_sufficiency_math"],
    "LANG": ["q_lang_like", "q_lang_understand", "q_effort_descriptive_lang",
             "q_time_sufficiency_lang"],
    "SCI": ["q_sci_like", "q_sci_understand", "q_effort_descriptive_sci",
            "q_time_sufficiency_sci"],
}
SEM_FEATURES = ["omission_rate", "cr_omission_rate", "mc_omission_rate",
                "partial_credit_rate", "distractor_rate", "other_rate",
                "conditions_met_share"]


def run_unit(year: str, subject: str) -> dict:
    students = pp.load_students(year).set_index("internal_student_id")
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    theta = pd.read_parquet(pp.SECURE_DIR / f"theta_{year}_{subject}.parquet"
                            ).set_index("internal_student_id")
    feats = sc.ensure_student_features(year)
    feats = (feats[feats["subject"] == subject]
             .set_index("internal_student_id"))

    df = (students[["school_pseudo_id", f"n_correct_{subject}"]
                   + [c for c in students.columns if c.startswith("q_")]]
          .join(lca[["type_class"]], how="inner")
          .join(theta["theta"], how="left")
          .join(feats[SEM_FEATURES], how="left"))
    df = df.rename(columns={f"n_correct_{subject}": "score"})
    df["score"] = df["score"].astype("Int64")
    df = df[df["score"].notna()]

    outcomes = (["theta"] + SEM_FEATURES
                + [c for c in GENERAL_SCALES + SUBJECT_SCALES[subject]
                   if c in df.columns and df[c].notna().sum() > 1000])

    res = mt.smd_table_with_bootstrap(
        df, stratum="score", group="type_class", outcomes=outcomes,
        cluster="school_pseudo_id", n_boot=300, seed=20250723)
    res["q_bh"] = mt.bh_adjust(res["p_value"])
    res.insert(0, "subject", subject)
    res.insert(0, "year", year)
    res.to_csv(OUT_RESTRICTED / f"same_score_smd_{year}_{subject}.csv",
               index=False)

    # profile mix within score-decile bands (suppressed -> public candidate)
    pct = df["score"].astype(float) / df["score"].max()
    df["score_band"] = pd.cut(pct, bins=np.arange(0, 1.01, 0.1),
                              include_lowest=True).astype(str)
    mix = mt.profile_mix_by_band(df.reset_index(), band="score_band",
                                 group="type_class")
    mix.insert(0, "subject", subject)
    mix.insert(0, "year", year)
    mix.to_csv(OUT_RESTRICTED / f"profile_mix_by_band_{year}_{subject}.csv",
               index=False)

    sig = res[(res["q_bh"] < 0.05) & (res["outcome"] != "theta")]
    theta_max = res.loc[res["outcome"] == "theta", "smd"].abs().max()
    print(f"[{year} {subject}] outcomes={len(outcomes)} "
          f"sig(q<.05)={len(sig)}/{len(res[res['outcome'] != 'theta'])} "
          f"max|SMD_theta|={theta_max:.3f} "
          f"max|SMD_sig|={sig['smd'].abs().max() if len(sig) else float('nan'):.3f}")
    return {"year": year, "subject": subject,
            "n_students": int(len(df)),
            "n_outcomes": len(outcomes),
            "n_significant_q05": int(len(sig)),
            "max_abs_smd_theta": float(theta_max)}


def main() -> None:
    only = sys.argv[1:] or None
    results = []
    for year, subject in UNITS:
        if only and f"{year}_{subject}" not in only:
            continue
        results.append(run_unit(year, subject))
    write_json(OUT_RESTRICTED / "08_same_score_analysis_run.json", {
        "results": results,
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "analysis.yaml", io.CONFIG_DIR / "privacy.yaml"]),
    })


if __name__ == "__main__":
    main()
