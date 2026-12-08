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

D. Persistence meta-analysis (table 15 and the forest figure) recomputed from
   the released score x theta-quartile SMDs with the documented archetype
   rule and a DerSimonian-Laird random-effects estimator, plus the
   eight-unit sensitivity (units with a distinct off-taxonomy class).

E. Synthetic teacher-facing report mock (main-text figure) generated from one
   internally consistent set of synthetic item outcomes.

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


# --------------------------------------------------------------------------- #
# D. persistence meta-analysis (DerSimonian-Laird)
# --------------------------------------------------------------------------- #
PUB_T = io.REPO_ROOT / "outputs" / "public" / "tables"
PUB_F = io.REPO_ROOT / "outputs" / "public" / "figures"
YEAR = {"H27": "2015", "H30": "2018", "R4": "2022", "R7": "2025"}
SUBJ = {"LANG": "Language", "MATH": "Mathematics", "SCI": "Science"}


def dl_pool(x: np.ndarray, se: np.ndarray) -> dict:
    w = 1 / se ** 2
    mu = (w * x).sum() / w.sum()
    q = (w * (x - mu) ** 2).sum()
    k = len(x)
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se ** 2 + tau2)
    m = (ws * x).sum() / ws.sum()
    s_ = np.sqrt(1 / ws.sum())
    return {"k_units": int(k), "pooled_smd": round(float(m), 3),
            "ci_lo": round(float(m - 1.96 * s_), 3),
            "ci_hi": round(float(m + 1.96 * s_), 3),
            "tau": round(float(np.sqrt(tau2)), 3),
            "I2_pct": round(float(max(0.0, (q - (k - 1)) / q) * 100), 1) if q > 0 else 0.0}


def persistence_meta() -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pd.read_csv(PUB_T / "table14_same_score_theta_smd.csv")
    rows = []
    for y, s_ in UNITS:
        q = f"q_effort_descriptive_{s_.lower()}"
        sub = t[(t.year == y) & (t.subject == s_) & (t.outcome == q)]
        if sub.empty:
            continue
        k_omit, k_other = archetype_classes(y, s_)
        cs = pd.read_csv(OUT_RESTRICTED / f"type_lca_class_summary_{y}_{s_}.csv"
                         ).set_index("class")
        distinct = bool(cs.loc[k_other, "p_other"] > cs.loc[k_omit, "p_other"])
        for lab, k in (("omission", k_omit), ("offtax", k_other)):
            r = sub[sub["class"] == f"Profile {k + 1}"].iloc[0]
            rows.append({"year": y, "subject": s_, "archetype": lab, "class": k,
                         "smd": float(r.smd), "ci_lo": float(r.ci_lo),
                         "ci_hi": float(r.ci_hi),
                         "se": float((r.ci_hi - r.ci_lo) / 3.92),
                         "q_bh": float(r.q_bh),
                         "distinct_offtax_class": distinct})
    per = pd.DataFrame(rows)
    pooled = []
    for lab in ("omission", "offtax"):
        x = per[per.archetype == lab]
        rec = dl_pool(x.smd.to_numpy(), x.se.to_numpy())
        rec.update({"archetype": lab, "subset": "all_units"})
        pooled.append(rec)
        if lab == "offtax":
            xd = x[x.distinct_offtax_class]
            rec = dl_pool(xd.smd.to_numpy(), xd.se.to_numpy())
            rec.update({"archetype": lab, "subset": "distinct_offtax_units"})
            pooled.append(rec)
    pooled = pd.DataFrame(pooled)[["archetype", "subset", "k_units", "pooled_smd",
                                   "ci_lo", "ci_hi", "tau", "I2_pct"]]
    # forest figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, lab, col, title in zip(axes, ("omission", "offtax"),
                                   ("#E8702A", "#4B3FBF"),
                                   ("Omission-heavy profile", "Off-taxonomy profile")):
        x = per[per.archetype == lab].reset_index(drop=True)
        labels = [f"{YEAR[r.year]} {SUBJ[r.subject]}" for r in x.itertuples()]
        ypos = np.arange(len(x))[::-1] + 1.5
        ax.errorbar(x.smd, ypos, xerr=[x.smd - x.ci_lo, x.ci_hi - x.smd],
                    fmt="o", color=col, ecolor=col, capsize=0, lw=2.2, ms=6)
        p = pooled[(pooled.archetype == lab) & (pooled.subset == "all_units")].iloc[0]
        ax.fill([p.ci_lo, p.pooled_smd, p.ci_hi, p.pooled_smd],
                [0.3, 0.55, 0.3, 0.05], color=col, alpha=0.9)
        ax.text(p.pooled_smd, -0.35,
                f"pooled {p.pooled_smd:+.2f} [{p.ci_lo:+.2f}, {p.ci_hi:+.2f}]",
                ha="center", va="top", fontsize=10)
        ax.set_yticks(list(ypos) + [0.3])
        ax.set_yticklabels(labels + ["Pooled (random effects)"], fontsize=9)
        ax.axvline(0, color="black", lw=1.2)
        ax.set_title(title, color=col, fontsize=12)
        ax.set_xlabel(r"SMD vs same-score, same-$\theta$-quartile peers", fontsize=10)
        ax.set_ylim(-0.9, len(x) + 1.2)
        ax.grid(axis="x", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Constructed-response persistence self-report by profile, per year $\\times$ subject",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(PUB_F / "fig_meta_forest_main.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    per.drop(columns=["se"]).to_csv(PUB_T / "table15a_meta_analysis_inputs.csv", index=False)
    pooled.to_csv(PUB_T / "table15_meta_analysis_persistence.csv", index=False)
    return per, pooled


# --------------------------------------------------------------------------- #
# E. synthetic teacher-facing report mock (internally consistent numbers)
# --------------------------------------------------------------------------- #
def teacher_report_mock() -> dict:
    """Two synthetic students on a 14-item booklet (6 constructed-response,
    8 selection items), identical total score, different composition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_items, n_cr = 14, 6
    A = {"correct": 6, "omitted": 4, "omitted_cr": 4, "interior_omissions": 3,
         "wrong_attempted": 4, "off_taxonomy": 1, "partial": 1, "distractor": 2}
    B = {"correct": 6, "omitted": 1, "omitted_cr": 1, "interior_omissions": 1,
         "wrong_attempted": 7, "off_taxonomy": 5, "partial": 1, "distractor": 1}
    for st in (A, B):
        assert st["correct"] + st["omitted"] + st["wrong_attempted"] == n_items
        st["attempted"] = n_items - st["omitted"]
        st["acc_attempted"] = st["correct"] / st["attempted"]
        st["score_pct"] = st["correct"] / n_items
        st["omit_pct"] = st["omitted"] / n_items
    assert A["correct"] == B["correct"]

    import textwrap

    def panel(ax, name, st, tag, color, width=62):
        ax.set_axis_off()
        ev = (f"Total score: {st['correct']}/{n_items} items correct ({st['score_pct']:.0%}). "
              f"Omitted: {st['omitted']}/{n_items} ({st['omit_pct']:.0%}), on constructed-response items "
              f"({st['omitted_cr']}/{n_cr}); {st['interior_omissions']} of {st['omitted']} interior (a later item answered). "
              f"Attempted but not correct: {st['wrong_attempted']} "
              f"(out-of-taxonomy {st['off_taxonomy']}, partial credit {st['partial']}, distractor {st['distractor']}). "
              f"Accuracy on attempted items: {st['correct']}/{st['attempted']} = {st['acc_attempted']:.2f}.")
        if tag.startswith("omission"):
            hyp = ("The score is lowered by abandoning written items mid-test, not by low "
                   "accuracy on what was attempted.")
            qs = ("Does the student start written answers and stop? Is blank-leaving specific "
                  "to writing tasks? Does it change with a worked example?")
            sup = ("Supported attempting (scaffolded partial answers, credit-for-conditions "
                   "feedback), before re-teaching content.")
        else:
            hyp = ("The student persists on every item but produces answers the scoring "
                   "taxonomy does not recognize.")
            qs = ("Are written answers off-task, mis-formatted, or answering a different "
                  "question? Does the student read the task demand?")
            sup = ("Feedback on aligning responses with task demands (what the scoring "
                   "conditions ask for), rather than motivation work.")
        blocks = [("Observed evidence", ev), ("Interpretive hypothesis", hyp),
                  ("Questions for the teacher", qs), ("Candidate support to test", sup)]
        ax.text(0.02, 0.97, f"{name}  -  {tag}", fontsize=11.5, fontweight="bold",
                color=color, va="top", transform=ax.transAxes)
        y = 0.88
        for head, body in blocks:
            ax.text(0.02, y, head, fontsize=9.5, fontweight="bold", va="top",
                    transform=ax.transAxes, color="#333333")
            y -= 0.055
            lines = textwrap.wrap(body, width)
            ax.text(0.02, y, "\n".join(lines), fontsize=8.8, va="top",
                    transform=ax.transAxes, linespacing=1.3)
            y -= 0.043 * len(lines) + 0.04
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=color,
                                   lw=1.6, transform=ax.transAxes, clip_on=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    panel(axes[0], "Student A", A, "omission-heavy profile", "#E8702A")
    panel(axes[1], "Student B", B, "off-taxonomy profile", "#4B3FBF")
    fig.suptitle(f"Same total score ({A['correct']}/{n_items}), different response processes: "
                 "illustrative report for two synthetic students", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.5)
    fig.savefig(PUB_F / "fig9_teacher_report_mock.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"A": A, "B": B}


def main() -> None:
    per, pooled = persistence_meta()
    print(per.to_string()); print(pooled.to_string())
    print(teacher_report_mock())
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
