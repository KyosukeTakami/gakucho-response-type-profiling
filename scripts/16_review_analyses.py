#!/usr/bin/env python3
"""Analyses requested in mock review (script 16).

A. Omitted vs not-reached (Reviewer 3, M1): booklet-position analysis of
   omissions. For every omitted response, classify it as INTERIOR (at least
   one later item in the same booklet holds a non-omitted response) or
   TERMINAL (part of the trailing omission run). Report, per unit x profile:
   interior-omission share, omission rate by booklet-position third, and
   CR-vs-MC omission within the first two thirds ("early/mid") — where
   speededness cannot explain omission.

B. 2PL omission-scoring sensitivity (Reviewer 3, M3): refit the 2PL treating
   omitted responses as MISSING instead of incorrect; report corr(theta_std,
   theta_omit_missing) and refit the CR-omission binomial model with the
   alternative theta, comparing the key questionnaire coefficients.

Aggregate outputs only.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import baselines as bl, io, preprocessing as pp

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]


# --------------------------------------------------------------------------- #
# A. positional omission analysis
# --------------------------------------------------------------------------- #
def positional_analysis(year: str, subject: str) -> pd.DataFrame:
    long = pp.load_long(year)
    sub = long[long["subject"] == subject].copy()
    sem = pd.read_parquet(OUT_RESTRICTED / "semantic_taxonomy.parquet")
    fmt = sem.groupby("item_id")["item_format"].first()
    sub["is_cr"] = sub["item_id"].map(fmt).isin(["CR", "CR_simple"])

    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet")
    cls = lca.set_index("internal_student_id")["type_class"]
    sub["type_class"] = sub["internal_student_id"].map(cls)

    # per booklet: position third and, per student, the last non-omitted index
    sub = sub.sort_values(["internal_student_id", "booklet", "item_index"])
    n_items_bk = sub.groupby("booklet")["item_index"].transform("max")
    sub["pos_third"] = np.minimum(
        2, ((sub["item_index"] - 1) * 3 / n_items_bk).astype(int))

    answered = sub[~sub["is_omitted"]]
    last_answered = (answered.groupby(
        ["internal_student_id", "booklet"])["item_index"].max()
        .rename("last_answered"))
    sub = sub.join(last_answered, on=["internal_student_id", "booklet"])
    sub["last_answered"] = sub["last_answered"].fillna(0)
    om = sub[sub["is_omitted"]].copy()
    om["interior"] = om["item_index"] < om["last_answered"]

    rows = []
    for k, g in sub.groupby("type_class"):
        gom = om[om["type_class"] == k]
        n_om = len(gom)
        rec = {"year": year, "subject": subject, "class": int(k),
               "n_students": int(g["internal_student_id"].nunique()),
               "n_omissions": int(n_om),
               "interior_omission_share": round(
                   float(gom["interior"].mean()), 4) if n_om else np.nan}
        for t, name in [(0, "first"), (1, "middle"), (2, "last")]:
            gt = g[g["pos_third"] == t]
            rec[f"omit_rate_{name}_third"] = round(
                float(gt["is_omitted"].mean()), 4)
        earlymid = g[g["pos_third"] < 2]
        for cr, name in [(True, "cr"), (False, "mc")]:
            gc = earlymid[earlymid["is_cr"] == cr]
            rec[f"omit_rate_earlymid_{name}"] = round(
                float(gc["is_omitted"].mean()), 4) if len(gc) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# B. 2PL omission-as-missing sensitivity
# --------------------------------------------------------------------------- #
def theta_sensitivity(year: str, subject: str) -> dict:
    import statsmodels.api as sm

    long = pp.load_long(year)
    sub = long[long["subject"] == subject]
    y = bl.binary_wide(long, subject)
    # alternative: omitted -> missing
    om = sub[sub["is_omitted"]]
    y_alt = y.copy()
    om_idx = om.set_index(["internal_student_id", "item_id"]).index
    stacked = y_alt.stack(future_stack=True)
    stacked.loc[stacked.index.isin(om_idx)] = np.nan
    y_alt = stacked.unstack()
    y_alt = y_alt.reindex(index=y.index, columns=y.columns)

    f_alt = bl.fit_2pl(y_alt.to_numpy(dtype=float), list(y_alt.columns))
    theta_alt = bl.eap_theta(y_alt.to_numpy(dtype=float), f_alt)
    theta_std = pd.read_parquet(
        pp.SECURE_DIR / f"theta_{year}_{subject}.parquet"
    ).set_index("internal_student_id")["theta"]
    ts = theta_std.reindex(y_alt.index).to_numpy()
    ok = np.isfinite(ts) & np.isfinite(theta_alt)
    corr = float(np.corrcoef(ts[ok], theta_alt[ok])[0, 1])

    # refit the omission model with theta_alt
    mod = __import__("importlib").import_module("10_fit_multilevel_models")
    df, scales = mod.build_frame(year, subject)
    alt = pd.Series(theta_alt, index=y_alt.index, name="theta_alt")
    df = df.join(alt)
    df["z_theta"] = mod.zscore(df["theta_alt"])   # swap in alternative theta
    res = mod.fit_omission_model(df, scales, year, subject)
    key_terms = [t for t in res["term"]
                 if t.startswith(("z_q_effort", "z_q_planned", "z_q_study"))]
    orig = pd.read_csv(OUT_RESTRICTED / "multilevel_models.csv")
    orig = orig[(orig["year"] == year) & (orig["subject"] == subject)
                & (orig["model"] == "cr_omission_binomial")]
    comp = {}
    for t in key_terms:
        a = res.loc[res["term"] == t, "coef"]
        b = orig.loc[orig["term"] == t, "coef"]
        if len(a) and len(b):
            comp[t] = {"alt_theta": round(float(a.iloc[0]), 4),
                       "original": round(float(b.iloc[0]), 4)}
    return {"year": year, "subject": subject,
            "corr_theta_std_vs_omitmissing": round(corr, 4),
            "key_coefficients": comp}


def run_unit(args):
    year, subject = args
    pos = positional_analysis(year, subject)
    sens = theta_sensitivity(year, subject)
    focal = pos.loc[pos["n_omissions"].idxmax()]
    print(f"[{year} {subject}] interior-omission share (omit-heavy class "
          f"{int(focal['class'])}): {focal['interior_omission_share']:.2f} "
          f"earlymid CR {focal['omit_rate_earlymid_cr']:.3f} vs MC "
          f"{focal['omit_rate_earlymid_mc']:.3f} | corr(theta,theta_alt)="
          f"{sens['corr_theta_std_vs_omitmissing']:.3f}")
    return pos, sens


def cosine_null_baseline() -> dict:
    """Reference distribution for the cross-year cosine (Reviewer 3, M4):
    matched (Hungarian) vs all non-matched class pairings, cross-year within
    subject."""
    from itertools import combinations

    prof = pd.read_csv(OUT_RESTRICTED / "class_semantic_profiles.csv")
    from lak_response_profiles import semantic_coding as sc
    feats = [c for c in sc.STUDENT_FEATURES if c in prof.columns]
    sim = pd.read_csv(OUT_RESTRICTED / "replication_profile_similarity.csv")
    matched = sim[sim["comparison"] == "cross_year"]

    def cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na and nb else np.nan

    null_vals, matched_pairs = [], set()
    for _, r in matched.iterrows():
        matched_pairs.add((r["year_a"], r["subject_a"], r["class_a"],
                           r["year_b"], r["subject_b"], r["class_b"]))
    units = prof[["year", "subject"]].drop_duplicates().itertuples(
        index=False, name=None)
    by_unit = {u: prof[(prof["year"] == u[0]) & (prof["subject"] == u[1])]
               for u in units}
    for (u1, u2) in combinations(by_unit, 2):
        if u1[1] != u2[1]:
            continue
        p1, p2 = by_unit[u1], by_unit[u2]
        for _, a in p1.iterrows():
            for _, b in p2.iterrows():
                key = (u1[0], u1[1], a["type_class"],
                       u2[0], u2[1], b["type_class"])
                if key in matched_pairs:
                    continue
                null_vals.append(cos(a[feats].to_numpy(dtype=float),
                                     b[feats].to_numpy(dtype=float)))
    null_vals = np.array([v for v in null_vals if np.isfinite(v)])
    return {
        "matched_mean_cosine": round(float(matched["cosine"].mean()), 4),
        "nonmatched_mean_cosine": round(float(null_vals.mean()), 4),
        "nonmatched_p95": round(float(np.percentile(null_vals, 95)), 4),
        "n_nonmatched_pairs": int(len(null_vals)),
        "share_matched_above_null_p95": round(float(
            (matched["cosine"] > np.percentile(null_vals, 95)).mean()), 4),
    }


def main() -> None:
    sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
    only = sys.argv[1:] or None
    units = [u for u in UNITS if not only or f"{u[0]}_{u[1]}" in only]
    with ProcessPoolExecutor(max_workers=min(6, len(units))) as ex:
        results = list(ex.map(run_unit, units))
    pos = pd.concat([r[0] for r in results], ignore_index=True)
    pos.to_csv(OUT_RESTRICTED / "positional_omission.csv", index=False)
    sens = [r[1] for r in results]
    null = cosine_null_baseline()
    print("cosine null:", null)
    write_json(OUT_RESTRICTED / "16_review_analyses_run.json", {
        "theta_sensitivity": sens,
        "cosine_null": null,
        "meta": run_metadata(inputs=[], configs=[]),
    })


if __name__ == "__main__":
    main()
