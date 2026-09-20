#!/usr/bin/env python3
"""Cross-year / cross-subject replication (spec §6.8, Phase H, script 11).

Raw type_id classes are year-specific by construction, so replication is
evaluated at the levels that CAN transfer:
  1. class-level semantic feature profiles (z-scored means): cosine similarity
     with Hungarian matching across years (within subject) and across subjects
     (within year);
  2. questionnaire-coefficient consistency of the CR-omission model across
     units (sign agreement + correlation);
  3. same-score SMD direction consistency across years per subject.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import io, semantic_coding as sc

FEATS = [c for c in sc.STUDENT_FEATURES]


def profile_matrix(profiles: pd.DataFrame, year: str, subject: str):
    p = profiles[(profiles["year"] == year) & (profiles["subject"] == subject)]
    cols = [c for c in FEATS if c in p.columns and p[c].notna().all()]
    return p.sort_values("type_class"), p.sort_values("type_class")[cols].to_numpy(), cols


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def match_profiles(ma: np.ndarray, mb: np.ndarray):
    cost = np.zeros((ma.shape[0], mb.shape[0]))
    for i in range(ma.shape[0]):
        for j in range(mb.shape[0]):
            cost[i, j] = -cosine(ma[i], mb[j])
    if ma.shape[0] <= mb.shape[0]:
        ri, ci = linear_sum_assignment(cost)
    else:
        ci, ri = linear_sum_assignment(cost.T)
    return [(int(i), int(j), -float(cost[i, j])) for i, j in zip(ri, ci)]


def main() -> None:
    profiles = pd.read_csv(OUT_RESTRICTED / "class_semantic_profiles.csv")
    units = list(profiles[["year", "subject"]].drop_duplicates()
                 .itertuples(index=False, name=None))

    # 1. semantic profile similarity
    rows = []
    for (y1, s1), (y2, s2) in itertools.combinations(units, 2):
        same_subject = s1 == s2
        same_year = y1 == y2
        if not (same_subject or same_year):
            continue
        _, m1, c1 = profile_matrix(profiles, y1, s1)
        _, m2, c2 = profile_matrix(profiles, y2, s2)
        common = [c for c in c1 if c in c2]
        i1 = [c1.index(c) for c in common]
        i2 = [c2.index(c) for c in common]
        matches = match_profiles(m1[:, i1], m2[:, i2])
        for i, j, cos in matches:
            rows.append({"year_a": y1, "subject_a": s1, "class_a": i,
                         "year_b": y2, "subject_b": s2, "class_b": j,
                         "cosine": round(cos, 4),
                         "comparison": ("cross_year" if same_subject
                                        else "cross_subject")})
    sim = pd.DataFrame(rows)
    sim.to_csv(OUT_RESTRICTED / "replication_profile_similarity.csv",
               index=False)

    # 2. coefficient consistency (CR-omission model)
    ml = pd.read_csv(OUT_RESTRICTED / "multilevel_models.csv")
    om = ml[(ml["model"] == "cr_omission_binomial")
            & ml["term"].str.startswith("z_q_")]
    piv = om.pivot_table(index="term", columns=["year", "subject"],
                         values="coef")
    corr = piv.corr(min_periods=3)
    corr.to_csv(OUT_RESTRICTED / "replication_coefficient_correlation.csv")
    # sign agreement over terms present in >=2 units
    signs = np.sign(piv)
    agree = []
    for term, row in signs.iterrows():
        v = row.dropna()
        if len(v) >= 2:
            agree.append({"term": term, "n_units": int(len(v)),
                          "sign_agreement": float(
                              max((v > 0).mean(), (v < 0).mean()))})
    pd.DataFrame(agree).to_csv(
        OUT_RESTRICTED / "replication_sign_agreement.csv", index=False)

    # 3. same-score SMD direction consistency across years, per subject
    rows = []
    for (y, s) in units:
        f = OUT_RESTRICTED / f"same_score_smd_{y}_{s}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    smd = pd.concat(rows, ignore_index=True)
    ext = (smd[smd["outcome"] != "theta"]
           .loc[lambda d: d.groupby(["year", "subject", "outcome"])["smd"]
                .transform(lambda v: v.abs() == v.abs().max())]
           .assign(sign=lambda d: np.sign(d["smd"]),
                   sig=lambda d: d["q_bh"] < 0.05))
    cons = (ext.groupby(["subject", "outcome"])
            .agg(n_years=("year", "nunique"),
                 n_sig=("sig", "sum"),
                 mean_abs_smd=("smd", lambda v: float(v.abs().mean())),
                 sign_consistent=("sign", lambda v: float(
                     max((v > 0).mean(), (v < 0).mean()))))
            .reset_index())
    cons.to_csv(OUT_RESTRICTED / "replication_same_score_consistency.csv",
                index=False)

    summary = {
        "cross_year_mean_cosine": float(
            sim.loc[sim["comparison"] == "cross_year", "cosine"].mean()),
        "cross_subject_mean_cosine": float(
            sim.loc[sim["comparison"] == "cross_subject", "cosine"].mean()),
        "coef_corr_mean": float(corr.to_numpy()[np.triu_indices(len(corr), 1)]
                                .mean()) if len(corr) > 1 else np.nan,
        "n_terms_sign_agreement_1": int(
            (pd.DataFrame(agree)["sign_agreement"] == 1.0).sum()) if agree else 0,
    }
    print(summary)
    write_json(OUT_RESTRICTED / "11_cross_year_replication_run.json", {
        "summary": summary,
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
