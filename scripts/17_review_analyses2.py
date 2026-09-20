#!/usr/bin/env python3
"""Second batch of mock-review analyses (script 17).

1. (score x theta-band) stratified SMDs (Reviewer 2, MC2): recompute the key
   same-score questionnaire contrasts within joint strata of exact score and
   unit-wide theta quartile, so within-stratum ability separation cannot
   drive the questionnaire differences.
2. Pseudo-school proxy diagnostics (MC5): ICC(1) of the subject score under
   the proxy clustering (should be positive if the proxy preserves school
   variance) alongside the profile-membership ICC.
3. K±1 archetype persistence (MC3): fit K*-1 and K*+1 per unit and check the
   omission-heavy and off-taxonomy archetypes persist.
4. Anchored bootstrap stability (MC3): 20 bootstrap refits per unit with
   2 starts each, ARI against the REPORTED analysis solution.
5. Binary LCA at its own selected K (MC8): held-out LOIO correctness
   prediction at the binary model's own BIC-selected K.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (io, latent_class as lc, matching as mt,
                                   preprocessing as pp, semantic_coding as scg)

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
from importlib import import_module

_b = import_module("05_run_baselines")
_c = import_module("06_fit_response_type_lca")

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]
SEED = 88000
_DATA = None


# --------------------------------------------------------------------------- #
# 1. score x theta-band stratified SMDs
# --------------------------------------------------------------------------- #
KEY_Q = ["q_effort_descriptive_math", "q_effort_descriptive_lang",
         "q_effort_descriptive_sci", "q_planned_study",
         "q_study_time_weekday", "q_goal_orientation", "q_self_efficacy"]
SEM = ["omission_rate", "cr_omission_rate", "other_rate"]


def score_theta_smd(year: str, subject: str) -> pd.DataFrame:
    students = pp.load_students(year).set_index("internal_student_id")
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    theta = pd.read_parquet(pp.SECURE_DIR / f"theta_{year}_{subject}.parquet"
                            ).set_index("internal_student_id")
    feats = scg.ensure_student_features(year)
    feats = feats[feats["subject"] == subject].set_index("internal_student_id")
    df = (students[["school_pseudo_id", f"n_correct_{subject}"]
                   + [c for c in students.columns if c.startswith("q_")]]
          .join(lca[["type_class"]], how="inner")
          .join(theta["theta"], how="left")
          .join(feats[SEM], how="left")
          .rename(columns={f"n_correct_{subject}": "score"}))
    df = df[df["score"].notna() & df["theta"].notna()]
    df["theta_q"] = pd.qcut(df["theta"], 4, labels=False, duplicates="drop")
    df["stratum2"] = (df["score"].astype(int).astype(str) + "_"
                      + df["theta_q"].astype(str))
    outcomes = [c for c in KEY_Q if c in df.columns
                and df[c].notna().sum() > 1000] + SEM + ["theta"]
    res = mt.smd_table_with_bootstrap(
        df, stratum="stratum2", group="type_class", outcomes=outcomes,
        cluster="school_pseudo_id", n_boot=300, seed=SEED,
        min_stratum_n=20)
    res["q_bh"] = mt.bh_adjust(res["p_value"])
    res.insert(0, "subject", subject)
    res.insert(0, "year", year)
    return res


# --------------------------------------------------------------------------- #
# 2. proxy diagnostics: one-way ANOVA ICC(1)
# --------------------------------------------------------------------------- #
def icc1(values: pd.Series, groups: pd.Series) -> float:
    d = pd.DataFrame({"y": pd.to_numeric(values, errors="coerce"),
                      "g": groups}).dropna()
    grp = d.groupby("g")["y"]
    k = grp.size()
    n_bar = (k.sum() - (k ** 2).sum() / k.sum()) / (len(k) - 1)
    msb = (k * (grp.mean() - d["y"].mean()) ** 2).sum() / (len(k) - 1)
    msw = ((grp.var(ddof=1) * (k - 1)).sum()) / (k.sum() - len(k))
    return float((msb - msw) / (msb + (n_bar - 1) * msw))


def proxy_diagnostics(year: str, subject: str) -> dict:
    students = pp.load_students(year).set_index("internal_student_id")
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    df = students.join(lca[["type_class"]], how="inner")
    prof_omit = df.groupby("type_class").size()
    # most omission-heavy class from class summary
    cs = pd.read_csv(OUT_RESTRICTED / f"type_lca_class_summary_{year}_{subject}.csv")
    k_omit = int(cs.loc[cs["p_omit"].idxmax(), "class"])
    df["is_omit_profile"] = (df["type_class"] == k_omit).astype(float)
    return {
        "year": year, "subject": subject,
        "n_clusters": int(df["school_pseudo_id"].nunique()),
        "icc_score": round(icc1(df[f"n_correct_{subject}"],
                                df["school_pseudo_id"]), 4),
        "icc_omit_profile": round(icc1(df["is_omit_profile"],
                                       df["school_pseudo_id"]), 4),
    }


# --------------------------------------------------------------------------- #
# 3-5. LCA refits (parallel within unit)
# --------------------------------------------------------------------------- #
def _fit_boot(args):
    seed_off, = args
    rng = np.random.default_rng(SEED + seed_off)
    n = _DATA.codes.shape[0]
    idx = rng.integers(0, n, size=n)
    boot = lc.EncodedData(_DATA.codes[idx], _DATA.n_categories,
                          _DATA.item_ids, _DATA.category_values,
                          _DATA.student_ids[idx])
    k = int(args_k)
    return lc.fit_best(boot, k, n_starts=2, base_seed=SEED + 31 * seed_off)


def _fit_k(args):
    k, start = args
    return lc.fit_em(_DATA, k, seed=SEED + 500 * start + k)


def archetypes_present(fit: lc.LCAFit, tax: pd.DataFrame,
                       item_ids: list[str], cats: list[np.ndarray]) -> dict:
    attr = tax.set_index(["item_id", "local_type_id"])[
        ["is_omitted", "is_other"]]
    k = fit.pi.shape[0]
    omit_share = np.zeros(k)
    other_share = np.zeros(k)
    for j, item in enumerate(item_ids):
        om = np.array([bool(attr["is_omitted"].get((item, int(c)), False))
                       for c in cats[j]])
        ot = np.array([bool(attr["is_other"].get((item, int(c)), False))
                       for c in cats[j]])
        omit_share += fit.theta[j][:, om].sum(axis=1)
        other_share += fit.theta[j][:, ot].sum(axis=1)
    omit_share /= len(item_ids)
    other_share /= len(item_ids)
    pooled_omit = float(fit.class_shares @ omit_share)
    pooled_other = float(fit.class_shares @ other_share)
    return {
        "has_omission_class": bool((omit_share >= 2 * pooled_omit).any()
                                   and omit_share.max() >= 0.10),
        "max_omit_share": round(float(omit_share.max()), 3),
        "has_other_class": bool((other_share >= 1.5 * pooled_other).any()),
        "max_other_share": round(float(other_share.max()), 3),
    }


def run_unit_refits(year: str, subject: str, taxonomy: pd.DataFrame) -> dict:
    global _DATA, args_k
    wide = pp.wide_types(year, subject)
    data = lc.encode(wide)
    _DATA = data
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet")
    post_cols = sorted([c for c in lca.columns if c.startswith("post_")],
                       key=lambda c: int(c.split("_")[1]))
    k_sel = len(post_cols)
    ref_hard = lca.set_index("internal_student_id")[post_cols].to_numpy(
    ).argmax(axis=1)
    order = lca["internal_student_id"].to_numpy()
    idx = pd.Index(data.student_ids).get_indexer(order)

    tax = taxonomy[(taxonomy["year"] == year) & (taxonomy["subject"] == subject)]

    # 3. K±1 archetype persistence
    kpm = {}
    for k in (k_sel - 1, k_sel + 1):
        if k < 2 or k > 10:
            continue
        with ProcessPoolExecutor(max_workers=8) as ex:
            fits = list(ex.map(_fit_k, [(k, s) for s in range(6)]))
        best = max(fits, key=lambda f: f.log_likelihood)
        kpm[f"K{k}"] = archetypes_present(best, tax, data.item_ids,
                                          data.category_values)

    # 4. anchored bootstrap (20 refits, 2 starts each)
    from sklearn.metrics import adjusted_rand_score
    args_k = k_sel
    with ProcessPoolExecutor(max_workers=20) as ex:
        boots = list(ex.map(_fit_boot, [(i,) for i in range(20)]))
    aris = []
    for bf in boots:
        lr = lc._log_resp(data.codes, bf.pi, bf.theta)
        hard_b = lr.argmax(axis=1)[idx]
        aris.append(adjusted_rand_score(ref_hard, hard_b))
    anchored = {"n_boot": 20, "n_starts": 2,
                "ari_mean": round(float(np.mean(aris)), 3),
                "ari_p10": round(float(np.percentile(aris, 10)), 3),
                "ari_min": round(float(np.min(aris)), 3)}

    # 5. binary LCA at its own selected K -> LOIO on the same split
    long = pp.load_long(year)
    attr = tax.set_index(["item_id", "local_type_id"])["is_correct"]
    ymat = np.full(data.codes.shape, np.nan)
    correct_lookup = {}
    for j, item in enumerate(data.item_ids):
        cm = np.array([bool(attr.get((item, int(c)), False))
                       for c in data.category_values[j]])
        correct_lookup[item] = cm
        x = data.codes[:, j]
        obs = x >= 0
        ymat[obs, j] = cm[x[obs]].astype(float)
    bin_sel = pd.read_csv(
        OUT_RESTRICTED / f"binary_lca_selection_{year}_{subject}.csv")
    k_bin = _b.select_k(bin_sel)
    rng = np.random.default_rng(20250723)
    n = data.codes.shape[0]
    test_mask = rng.random(n) < 0.2
    dfull = lc.encode(pd.DataFrame(ymat, columns=data.item_ids,
                                   index=data.student_ids))
    dtr = lc.EncodedData(dfull.codes[~test_mask], dfull.n_categories,
                         dfull.item_ids, dfull.category_values,
                         dfull.student_ids[~test_mask])
    dte = lc.EncodedData(dfull.codes[test_mask], dfull.n_categories,
                         dfull.item_ids, dfull.category_values,
                         dfull.student_ids[test_mask])
    fit_b = lc.fit_best(dtr, k_bin, n_starts=3, base_seed=SEED + 9)
    blookup = {item: (dfull.category_values[j] == 1)
               for j, item in enumerate(dfull.item_ids)}
    pred = _c.loio_correct_prediction(dte, fit_b, blookup)
    from sklearn.metrics import log_loss
    ll_bin_own = float(log_loss(pred["y_true"],
                                pred["p_hat"].clip(1e-6, 1 - 1e-6)))

    print(f"[{year} {subject}] anchored boot ARI={anchored['ari_mean']:.3f} "
          f"(min {anchored['ari_min']:.3f}) K±1={kpm} "
          f"binary ownK={k_bin} LOIO={ll_bin_own:.4f}")
    return {"year": year, "subject": subject, "k_selected": k_sel,
            "anchored_bootstrap": anchored, "k_plus_minus": kpm,
            "binary_own_k": k_bin, "binary_own_k_loio_logloss": ll_bin_own}


def main() -> None:
    taxonomy = pd.read_parquet(
        io.REPO_ROOT / "outputs/restricted/tables/item_response_taxonomy.parquet")
    only = sys.argv[1:] or None
    units = [u for u in UNITS if not only or f"{u[0]}_{u[1]}" in only]

    # 1. score x theta stratified SMDs + 2. proxy diagnostics (serial, fast)
    frames, diags = [], []
    for y, s in units:
        frames.append(score_theta_smd(y, s))
        diags.append(proxy_diagnostics(y, s))
        print(f"[{y} {s}] score-theta SMD + ICC diag done "
              f"(icc_score={diags[-1]['icc_score']}, "
              f"icc_omit_profile={diags[-1]['icc_omit_profile']})")
    pd.concat(frames, ignore_index=True).to_csv(
        OUT_RESTRICTED / "same_score_theta_smd.csv", index=False)
    pd.DataFrame(diags).to_csv(OUT_RESTRICTED / "proxy_icc_diagnostics.csv",
                               index=False)

    # 3-5. refit-based checks
    results = [run_unit_refits(y, s, taxonomy) for y, s in units]
    write_json(OUT_RESTRICTED / "17_review_analyses2_run.json", {
        "refits": results,
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
