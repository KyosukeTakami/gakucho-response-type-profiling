#!/usr/bin/env python3
"""Camera-ready analyses requested by the LAK27 reviewers (script 19).

A. Incremental value of profile membership beyond simple response indices
   (Reviewer 1, point 1). Within joint strata of exact score x theta
   quartile (as in script 17), the persistence self-report is regressed on
   (i) two simple indices (omission share, out-of-taxonomy share), (ii) all
   seven student-level semantic indices, (iii) profile dummies, and (iv)
   indices + profile dummies. Reports within-stratum R^2, the increment of
   the profile block over each index set, and the omission-heavy /
   off-taxonomy coefficients (SD units, pseudo-school cluster-robust CIs)
   with and without the indices. A matched version additionally stratifies
   on omission-share bins (for the off-taxonomy archetype) and on
   out-of-taxonomy-share bins (for the omission archetype).

B. Stronger replication nulls (Reviewer 1, point 3). Cross-year matched
   cosine similarity recomputed (i) on class vectors residualized on class
   P(correct) across all classes, removing the ability gradient that makes
   high/medium/low classes resemble each other by construction; (ii) against
   a feature-permutation null that keeps the Hungarian optimisation; and
   (iii) as archetype correspondence: whether the omission-heavy and
   off-taxonomy classes match each other across years.

C. Class-level response-type probabilities for the exemplar unit and the
   partial-credit / distractor concentration check across units (Reviewer 1,
   point 2; Reviewer 2 response probabilities).

Aggregate outputs only (class-level rows with n in the thousands; strata
with >= 20 students per side).
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import linear_sum_assignment

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (io, matching as mt, preprocessing as pp,
                                   semantic_coding as scg)

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]
SEED = 180000
SEM2 = ["omission_rate", "other_rate"]
SEM7 = list(scg.STUDENT_FEATURES)


def archetype_classes(year: str, subject: str) -> tuple[int, int]:
    """Same rule as scripts 14/16: omission-heavy = max model-implied
    omission share; off-taxonomy = max out-of-taxonomy share among the
    remaining classes."""
    cs = pd.read_csv(OUT_RESTRICTED / f"type_lca_class_summary_{year}_{subject}.csv")
    k_omit = int(cs.loc[cs["p_omit"].idxmax(), "class"])
    rest = cs[cs["class"] != k_omit]
    return k_omit, int(rest.loc[rest["p_other"].idxmax(), "class"])


def unit_frame(year: str, subject: str) -> pd.DataFrame | None:
    students = pp.load_students(year).set_index("internal_student_id")
    q = f"q_effort_descriptive_{subject.lower()}"
    if q not in students.columns or students[q].notna().sum() < 1000:
        return None
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    theta = pd.read_parquet(pp.SECURE_DIR / f"theta_{year}_{subject}.parquet"
                            ).set_index("internal_student_id")
    feats = scg.ensure_student_features(year)
    feats = feats[feats["subject"] == subject].set_index("internal_student_id")
    df = (students[["school_pseudo_id", f"n_correct_{subject}", q]]
          .join(lca[["type_class"]], how="inner")
          .join(theta["theta"], how="left")
          .join(feats[SEM7], how="left")
          .rename(columns={f"n_correct_{subject}": "score", q: "persist"}))
    df = df.dropna(subset=["score", "theta", "persist"] + SEM7)
    df["theta_q"] = pd.qcut(df["theta"], 4, labels=False, duplicates="drop")
    df["stratum2"] = (df["score"].astype(int).astype(str) + "_"
                      + df["theta_q"].astype(str))
    df["persist_z"] = (df["persist"] - df["persist"].mean()) / df["persist"].std()
    for c in SEM7:
        sd = df[c].std()
        df[f"z_{c}"] = (df[c] - df[c].mean()) / sd if sd > 0 else 0.0
    return df


# --------------------------------------------------------------------------- #
# A. incremental value within score x theta strata
# --------------------------------------------------------------------------- #
def demean(df: pd.DataFrame, cols: list[str], by: str) -> pd.DataFrame:
    g = df.groupby(by)[cols]
    return df[cols] - g.transform("mean")


def incremental_value(year: str, subject: str) -> dict | None:
    df = unit_frame(year, subject)
    if df is None:
        return None
    k_omit, k_other = archetype_classes(year, subject)
    # keep strata with >= 20 students (fixed-effects estimate well defined)
    sz = df.groupby("stratum2")["persist_z"].transform("size")
    df = df[sz >= 20].copy()
    classes = sorted(df["type_class"].unique())
    ref = [k for k in classes if k not in (k_omit, k_other)][0]
    dummies = []
    for k in classes:
        if k == ref:
            continue
        df[f"prof_{k}"] = (df["type_class"] == k).astype(float)
        dummies.append(f"prof_{k}")
    z2 = [f"z_{c}" for c in SEM2]
    z7 = [f"z_{c}" for c in SEM7]
    groups = pd.factorize(df["school_pseudo_id"])[0]

    def fit(xcols):
        X = dm[xcols].to_numpy()
        res = sm.OLS(y, X).fit(cov_type="cluster",
                               cov_kwds={"groups": groups})
        return res

    df["arch_omit"] = (df["type_class"] == k_omit).astype(float)
    df["arch_other"] = (df["type_class"] == k_other).astype(float)
    arch = ["arch_omit", "arch_other"]
    allcols = ["persist_z"] + z7 + dummies + arch
    dm = demean(df, allcols, "stratum2")
    specs = {"idx2": z2, "idx7": z7, "prof": dummies,
             "idx2+prof": z2 + dummies, "idx7+prof": z7 + dummies,
             "arch": arch, "idx2+arch": z2 + arch, "idx7+arch": z7 + arch}
    y = dm["persist_z"].to_numpy()
    fits = {k: fit(v) for k, v in specs.items()}
    r2 = {k: float(1 - f.ssr / (y @ y)) for k, f in fits.items()}

    def coef(fitkey, name):
        f = fits[fitkey]
        if name not in specs[fitkey]:
            return (np.nan, np.nan, np.nan)
        i = specs[fitkey].index(name)
        ci = f.conf_int()[i]
        return (float(f.params[i]), float(ci[0]), float(ci[1]))

    # Wald test of the profile block given indices
    def block_p(fitkey):
        f = fits[fitkey]
        idx = [specs[fitkey].index(d) for d in dummies]
        R = np.zeros((len(idx), len(specs[fitkey])))
        for r_, i in enumerate(idx):
            R[r_, i] = 1.0
        return float(f.wald_test(R, scalar=True).pvalue)

    out = {"year": year, "subject": subject, "n": int(len(df)),
           "n_strata": int(df["stratum2"].nunique()),
           "k_omit": k_omit, "k_other": k_other, "ref_class": int(ref)}
    for k, v in r2.items():
        out[f"r2_{k}"] = round(v, 4)
    out["dr2_prof_over_idx2"] = round(r2["idx2+prof"] - r2["idx2"], 4)
    out["dr2_prof_over_idx7"] = round(r2["idx7+prof"] - r2["idx7"], 4)
    out["dr2_idx2_over_prof"] = round(r2["idx2+prof"] - r2["prof"], 4)
    out["dr2_idx7_over_prof"] = round(r2["idx7+prof"] - r2["prof"], 4)
    out["p_prof_block_given_idx2"] = block_p("idx2+prof")
    out["p_prof_block_given_idx7"] = block_p("idx7+prof")
    for lab, k in (("omit", "arch_omit"), ("other", "arch_other")):
        for fk, tag in (("arch", "alone"), ("idx2+arch", "given_idx2"),
                        ("idx7+arch", "given_idx7")):
            b, lo, hi = coef(fk, k)
            out[f"b_{lab}_{tag}"] = round(b, 3)
            out[f"b_{lab}_{tag}_lo"] = round(lo, 3)
            out[f"b_{lab}_{tag}_hi"] = round(hi, 3)
    for fk, tag in (("idx2", "idx2"), ("idx2+prof", "given_prof")):
        for c in SEM2:
            b, lo, hi = coef(fk, f"z_{c}")
            out[f"b_{c}_{tag}"] = round(b, 3)
            out[f"b_{c}_{tag}_lo"] = round(lo, 3)
            out[f"b_{c}_{tag}_hi"] = round(hi, 3)
    return out


def index_bins(v: pd.Series) -> pd.Series:
    """Three bins robust to zero inflation: zero / below-median positive /
    above-median positive."""
    pos = v[v > 0]
    med = pos.median() if len(pos) else 0.0
    return pd.Series(np.where(v <= 0, 0, np.where(v <= med, 1, 2)),
                     index=v.index)


def matched_smd(year: str, subject: str) -> pd.DataFrame | None:
    df = unit_frame(year, subject)
    if df is None:
        return None
    k_omit, k_other = archetype_classes(year, subject)
    df["omit_bin"] = index_bins(df["omission_rate"])
    df["other_bin"] = index_bins(df["other_rate"])
    df["stratum_omitbin"] = df["stratum2"] + "_" + df["omit_bin"].astype(str)
    df["stratum_otherbin"] = df["stratum2"] + "_" + df["other_bin"].astype(str)
    df["stratum_both"] = df["stratum_omitbin"] + "_" + df["other_bin"].astype(str)
    rows = []
    for strat, label in (("stratum2", "score_theta"),
                         ("stratum_omitbin", "score_theta_omitbin"),
                         ("stratum_otherbin", "score_theta_otherbin"),
                         ("stratum_both", "score_theta_both_bins")):
        res = mt.smd_table_with_bootstrap(
            df, stratum=strat, group="type_class", outcomes=["persist_z"],
            cluster="school_pseudo_id", n_boot=300, seed=SEED,
            min_stratum_n=20)
        res = res[res["class"].isin([k_omit, k_other])].copy()
        res["archetype"] = np.where(res["class"] == k_omit, "omission",
                                    "offtax")
        res["stratification"] = label
        rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "subject", subject)
    out.insert(0, "year", year)
    return out[["year", "subject", "archetype", "stratification", "smd",
                "ci_lo", "ci_hi", "p_value", "n_focal", "n_rest", "n_strata"]]


# --------------------------------------------------------------------------- #
# B. replication nulls
# --------------------------------------------------------------------------- #
def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def hungarian(ma, mb):
    cost = np.array([[-cosine(a, b) for b in mb] for a in ma])
    if ma.shape[0] <= mb.shape[0]:
        ri, ci = linear_sum_assignment(cost)
    else:
        ci, ri = linear_sum_assignment(cost.T)
    return [(int(i), int(j), -float(cost[i, j])) for i, j in zip(ri, ci)]


def replication_nulls() -> tuple[pd.DataFrame, dict]:
    prof = pd.read_csv(OUT_RESTRICTED / "class_semantic_profiles.csv")
    summ = pd.concat([pd.read_csv(OUT_RESTRICTED /
                                  f"type_lca_class_summary_{y}_{s}.csv")
                      for y, s in UNITS], ignore_index=True)
    prof = prof.merge(summ[["year", "subject", "class", "p_corr", "p_omit",
                            "p_other"]],
                      left_on=["year", "subject", "type_class"],
                      right_on=["year", "subject", "class"], how="left")
    feats = SEM7
    # residualize each (z-scored) feature on class P(correct) across all classes
    X = np.column_stack([np.ones(len(prof)), prof["p_corr"].to_numpy()])
    resid = {}
    r2_feat = {}
    for c in feats:
        yv = prof[c].to_numpy()
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        res = yv - X @ beta
        resid[f"res_{c}"] = res
        r2_feat[c] = round(float(1 - res.var() / yv.var()), 3)
    prof = pd.concat([prof, pd.DataFrame(resid, index=prof.index)], axis=1)
    rfeats = [f"res_{c}" for c in feats]

    rng = np.random.default_rng(SEED)
    rows, null_raw, null_res = [], [], []
    N_PERM = 500
    corr_rows = []
    for (y1, s1), (y2, s2) in itertools.combinations(UNITS, 2):
        if s1 != s2:
            continue
        p1 = prof[(prof.year == y1) & (prof.subject == s1)].sort_values("type_class")
        p2 = prof[(prof.year == y2) & (prof.subject == s2)].sort_values("type_class")
        for kind, cols in (("raw", feats), ("residualized", rfeats)):
            m1, m2 = p1[cols].to_numpy(), p2[cols].to_numpy()
            matches = hungarian(m1, m2)
            # ability-rank matching (by p_corr) as a comparison
            r1 = p1["p_corr"].rank().to_numpy(); r2_ = p2["p_corr"].rank().to_numpy()
            for i, j, cos in matches:
                rows.append({"subject": s1, "year_a": y1, "year_b": y2,
                             "class_a": int(p1.iloc[i]["type_class"]),
                             "class_b": int(p2.iloc[j]["type_class"]),
                             "kind": kind, "cosine": round(cos, 4),
                             "same_ability_rank": bool(
                                 (r1[i] <= len(r1) / 2) == (r2_[j] <= len(r2_) / 2))})
            # non-matched reference: all pairs not in the matching
            matched = {(i, j) for i, j, _ in matches}
            nm = [cosine(m1[i], m2[j]) for i in range(len(m1))
                  for j in range(len(m2)) if (i, j) not in matched]
            # permutation null preserving Hungarian optimisation: permute the
            # feature order independently within every class of unit B
            perm_means = []
            for _ in range(N_PERM):
                mb = np.array([v[rng.permutation(len(v))] for v in m2])
                perm_means.append(np.mean([c for _, _, c in hungarian(m1, mb)]))
            obs = np.mean([c for _, _, c in matches])
            rec = {"subject": s1, "year_a": y1, "year_b": y2, "kind": kind,
                   "mean_matched_cosine": round(float(obs), 4),
                   "mean_nonmatched_cosine": round(float(np.mean(nm)), 4),
                   "perm_null_mean": round(float(np.mean(perm_means)), 4),
                   "perm_null_p95": round(float(np.percentile(perm_means, 95)), 4),
                   "perm_null_max": round(float(np.max(perm_means)), 4),
                   "perm_p_value": round(float((np.sum(np.array(perm_means) >= obs) + 1)
                                               / (N_PERM + 1)), 4)}
            (null_raw if kind == "raw" else null_res).append(rec)
        # archetype correspondence (raw vectors)
        m1, m2 = p1[feats].to_numpy(), p2[feats].to_numpy()
        matches = hungarian(m1, m2)
        a1 = archetype_classes(y1, s1)
        a2 = archetype_classes(y2, s2)
        mp = {int(p1.iloc[i]["type_class"]): int(p2.iloc[j]["type_class"])
              for i, j, _ in matches}
        mp_rev = {v: k for k, v in mp.items()}
        corr_rows.append({"subject": s1, "year_a": y1, "year_b": y2,
                          "omission_archetypes_matched":
                              mp.get(a1[0]) == a2[0] or mp_rev.get(a2[0]) == a1[0],
                          "offtax_archetypes_matched":
                              mp.get(a1[1]) == a2[1] or mp_rev.get(a2[1]) == a1[1]})
    pairs = pd.DataFrame(rows)
    nulls = pd.DataFrame(null_raw + null_res)
    corr = pd.DataFrame(corr_rows)
    summary = {
        "feature_r2_on_p_correct": r2_feat,
        "n_pairs_cross_year": int(len(nulls) // 2),
        "raw": {
            "mean_matched": round(float(nulls[nulls.kind == "raw"]["mean_matched_cosine"].mean()), 4),
            "mean_nonmatched": round(float(nulls[nulls.kind == "raw"]["mean_nonmatched_cosine"].mean()), 4),
            "perm_null_mean": round(float(nulls[nulls.kind == "raw"]["perm_null_mean"].mean()), 4),
            "perm_null_p95_max": round(float(nulls[nulls.kind == "raw"]["perm_null_p95"].max()), 4),
            "n_pairs_perm_p_lt_05": int((nulls[nulls.kind == "raw"]["perm_p_value"] < 0.05).sum()),
            "matched_pairs_min": round(float(pairs[pairs.kind == "raw"]["cosine"].min()), 4),
            "matched_pairs_p05": round(float(pairs[pairs.kind == "raw"]["cosine"].quantile(0.05)), 4),
        },
        "residualized": {
            "mean_matched": round(float(nulls[nulls.kind == "residualized"]["mean_matched_cosine"].mean()), 4),
            "mean_nonmatched": round(float(nulls[nulls.kind == "residualized"]["mean_nonmatched_cosine"].mean()), 4),
            "perm_null_mean": round(float(nulls[nulls.kind == "residualized"]["perm_null_mean"].mean()), 4),
            "perm_null_p95_max": round(float(nulls[nulls.kind == "residualized"]["perm_null_p95"].max()), 4),
            "n_pairs_perm_p_lt_05": int((nulls[nulls.kind == "residualized"]["perm_p_value"] < 0.05).sum()),
            "matched_pairs_min": round(float(pairs[pairs.kind == "residualized"]["cosine"].min()), 4),
            "matched_pairs_p05": round(float(pairs[pairs.kind == "residualized"]["cosine"].quantile(0.05)), 4),
            "matched_pairs_median": round(float(pairs[pairs.kind == "residualized"]["cosine"].median()), 4),
            "share_matched_ge_0_5": round(float((pairs[pairs.kind == "residualized"]["cosine"] >= 0.5).mean()), 4),
        },
        "archetype_correspondence": {
            "n_pairs": int(len(corr)),
            "omission_matched": int(corr["omission_archetypes_matched"].sum()),
            "offtax_matched": int(corr["offtax_archetypes_matched"].sum()),
        },
    }
    pairs.to_csv(OUT_RESTRICTED / "cr_replication_pairs.csv", index=False)
    nulls.to_csv(OUT_RESTRICTED / "cr_replication_nulls.csv", index=False)
    corr.to_csv(OUT_RESTRICTED / "cr_archetype_correspondence.csv", index=False)
    return nulls, summary


# --------------------------------------------------------------------------- #
# C. class-level probabilities and concentration check
# --------------------------------------------------------------------------- #
def class_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    prof = pd.read_csv(OUT_RESTRICTED / "class_semantic_profiles.csv")
    summ = pd.concat([pd.read_csv(OUT_RESTRICTED /
                                  f"type_lca_class_summary_{y}_{s}.csv")
                      for y, s in UNITS], ignore_index=True)
    m = summ.merge(prof, left_on=["year", "subject", "class"],
                   right_on=["year", "subject", "type_class"])
    ex = m[(m.year == "R4") & (m.subject == "MATH")].copy()
    ex = ex[["class", "share", "n_students_hard", "p_corr", "p_omit", "p_other",
             "cr_omission_rate_raw", "mc_omission_rate_raw",
             "partial_credit_rate_raw", "distractor_rate_raw",
             "conditions_met_share_raw"]].round(3)
    rows = []
    for (y, s), g in m.groupby(["year", "subject"]):
        g = g.set_index("class")
        k_omit, k_other = archetype_classes(y, s)
        k_pc, k_dis = int(g["partial_credit_rate"].idxmax()), int(g["distractor_rate"].idxmax())
        k_low = int(g["p_corr"].idxmin())
        rows.append({"year": y, "subject": s, "K": int(len(g)),
                     "max_class_z_omission": round(float(g["omission_rate"].max()), 2),
                     "max_class_z_other": round(float(g["other_rate"].max()), 2),
                     "max_class_z_partial_credit": round(float(g["partial_credit_rate"].max()), 2),
                     "max_class_z_distractor": round(float(g["distractor_rate"].max()), 2),
                     "partial_credit_max_class_is_archetype":
                         k_pc in (k_omit, k_other),
                     "distractor_max_class_is_omission_or_lowest_accuracy":
                         k_dis in (k_omit, k_low),
                     "p_corr_min": round(float(g["p_corr"].min()), 2),
                     "p_corr_max": round(float(g["p_corr"].max()), 2)})
    return ex, pd.DataFrame(rows)


def main() -> None:
    inc = [r for r in (incremental_value(y, s) for y, s in UNITS) if r]
    inc = pd.DataFrame(inc)
    inc.to_csv(OUT_RESTRICTED / "cr_incremental_value.csv", index=False)
    msmd = pd.concat([r for r in (matched_smd(y, s) for y, s in UNITS)
                      if r is not None], ignore_index=True)
    msmd.to_csv(OUT_RESTRICTED / "cr_matched_smd_index_bins.csv", index=False)
    nulls, rsum = replication_nulls()
    ex, conc = class_tables()
    ex.to_csv(OUT_RESTRICTED / "cr_exemplar_class_table_R4_MATH.csv", index=False)
    conc.to_csv(OUT_RESTRICTED / "cr_concentration_check.csv", index=False)
    import platform
    import sklearn, scipy, statsmodels, matplotlib
    write_json(OUT_RESTRICTED / "19_camera_ready_run.json", {
        "incremental_value_summary": {
            "n_units": int(len(inc)),
            "dr2_prof_over_idx2_range": [float(inc["dr2_prof_over_idx2"].min()),
                                         float(inc["dr2_prof_over_idx2"].max())],
            "dr2_prof_over_idx7_range": [float(inc["dr2_prof_over_idx7"].min()),
                                         float(inc["dr2_prof_over_idx7"].max())],
            "dr2_idx2_over_prof_range": [float(inc["dr2_idx2_over_prof"].min()),
                                         float(inc["dr2_idx2_over_prof"].max())],
            "r2_idx2_range": [float(inc["r2_idx2"].min()), float(inc["r2_idx2"].max())],
            "r2_prof_range": [float(inc["r2_prof"].min()), float(inc["r2_prof"].max())],
            "r2_idx7_range": [float(inc["r2_idx7"].min()), float(inc["r2_idx7"].max())],
        },
        "replication_summary": rsum,
        "software": {"python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                     "statsmodels": statsmodels.__version__,
                     "matplotlib": matplotlib.__version__},
        "meta": run_metadata([], [io.REPO_ROOT / "config" / "analysis.yaml",
                                 io.REPO_ROOT / "config" / "privacy.yaml"]),
    })
    print(inc.to_string())
    print(msmd.to_string())
    print(nulls.to_string())
    print(ex.to_string())
    print(conc.to_string())
    print(rsum)


if __name__ == "__main__":
    main()
