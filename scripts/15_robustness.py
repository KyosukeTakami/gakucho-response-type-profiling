#!/usr/bin/env python3
"""Robustness analyses requested in internal review (script 15).

1. Classification uncertainty: recompute the same-score profile contrasts with
   POSTERIOR-WEIGHTED group membership (each student contributes weight
   p(class=k) to the focal side and 1-p to the rest) and compare with the
   modal-assignment SMDs. Report per-unit max |delta| and correlation.
2. Multi-start sensitivity: refit the selected-K type LCA with 30 fresh random
   starts per unit; report log-likelihood change and ARI vs the original
   solution.
3. Extended bootstrap stability (20 refits) for the two least stable units
   (H27 SCI, R7 LANG).

Aggregate outputs only.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (io, latent_class as lc, preprocessing as pp,
                                   semantic_coding as sc)

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]
SEED = 77000
WEAK_UNITS = [("H27", "SCI"), ("R7", "LANG")]

KEY_OUTCOMES = ["omission_rate", "cr_omission_rate", "partial_credit_rate",
                "distractor_rate", "other_rate", "conditions_met_share"]


def weighted_stratified_smd(df: pd.DataFrame, post: np.ndarray, *,
                            stratum: str, outcome: str,
                            min_stratum_n: float = 20.0) -> float:
    """Pooled within-stratum SMD with soft (posterior) group membership."""
    y = df[outcome].to_numpy(dtype=float)
    s_codes, _ = pd.factorize(df[stratum], sort=True)
    ok = np.isfinite(y) & (s_codes >= 0)
    y, w, s_codes = y[ok], post[ok], s_codes[ok]
    n_s = s_codes.max() + 1
    agg = np.zeros((n_s, 2, 3))   # side 0=focal,1=rest ; [n, sum, sumsq]
    for side, wt in ((0, w), (1, 1 - w)):
        np.add.at(agg, (s_codes, side, 0), wt)
        np.add.at(agg, (s_codes, side, 1), wt * y)
        np.add.at(agg, (s_codes, side, 2), wt * y * y)
    n_a, n_b = agg[:, 0, 0], agg[:, 1, 0]
    m = (n_a >= min_stratum_n) & (n_b >= min_stratum_n)
    if not m.any():
        return np.nan
    mu_a = agg[m, 0, 1] / n_a[m]
    mu_b = agg[m, 1, 1] / n_b[m]
    va = np.clip(agg[m, 0, 2] / n_a[m] - mu_a ** 2, 0, None)
    vb = np.clip(agg[m, 1, 2] / n_b[m] - mu_b ** 2, 0, None)
    sd = np.sqrt((n_a[m] * va + n_b[m] * vb) / (n_a[m] + n_b[m]))
    wgt = 2 * n_a[m] * n_b[m] / (n_a[m] + n_b[m])
    diff = ((mu_a - mu_b) * wgt).sum() / wgt.sum()
    psd = (sd * wgt).sum() / wgt.sum()
    return float(diff / psd) if psd > 0 else np.nan


def posterior_weighting_check(year: str, subject: str) -> pd.DataFrame:
    students = pp.load_students(year).set_index("internal_student_id")
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    feats = sc.ensure_student_features(year)
    feats = feats[feats["subject"] == subject].set_index("internal_student_id")
    hard_smd = pd.read_csv(OUT_RESTRICTED / f"same_score_smd_{year}_{subject}.csv")

    q_cols = [c for c in students.columns if c.startswith("q_")]
    df = (students[[f"n_correct_{subject}"] + q_cols]
          .join(lca, how="inner").join(feats[KEY_OUTCOMES], how="left")
          .rename(columns={f"n_correct_{subject}": "score"}))
    df = df[df["score"].notna()]
    post_cols = sorted([c for c in df.columns if c.startswith("post_")],
                       key=lambda c: int(c.split("_")[1]))
    outcomes = KEY_OUTCOMES + [c for c in q_cols
                               if c in set(hard_smd["outcome"])]
    rows = []
    for k, pc in enumerate(post_cols):
        post = df[pc].to_numpy(dtype=float)
        for outcome in outcomes:
            soft = weighted_stratified_smd(df, post, stratum="score",
                                           outcome=outcome)
            hard = hard_smd.loc[(hard_smd["class"] == k)
                                & (hard_smd["outcome"] == outcome), "smd"]
            rows.append({"year": year, "subject": subject, "class": k,
                         "outcome": outcome, "smd_hard": float(hard.iloc[0])
                         if len(hard) else np.nan, "smd_posterior": soft})
    return pd.DataFrame(rows)


def multistart_check(args) -> dict:
    year, subject = args
    wide = pp.wide_types(year, subject)
    data = lc.encode(wide)
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet")
    post_cols = sorted([c for c in lca.columns if c.startswith("post_")],
                       key=lambda c: int(c.split("_")[1]))
    k = len(post_cols)
    hard_orig = lca[post_cols].to_numpy().argmax(axis=1)
    sel = pd.read_csv(OUT_RESTRICTED / f"type_lca_selection_{year}_{subject}.csv")
    ll_orig = float(sel.loc[sel["k"] == k, "log_likelihood"].iloc[0])

    fit = lc.fit_best(data, k, n_starts=30, base_seed=SEED)
    hard_new = fit.responsibilities.argmax(axis=1)
    from sklearn.metrics import adjusted_rand_score
    order = lca["internal_student_id"].to_numpy()
    idx = pd.Index(data.student_ids).get_indexer(order)
    ari = adjusted_rand_score(hard_orig, hard_new[idx])
    rel_gain = (fit.log_likelihood - ll_orig) / abs(ll_orig)
    res = {"year": year, "subject": subject, "k": k,
           "ll_original": ll_orig, "ll_30starts": fit.log_likelihood,
           "rel_ll_gain": float(rel_gain), "ari_vs_original": float(ari)}
    if (year, subject) in WEAK_UNITS:
        res["extended_bootstrap"] = lc.bootstrap_stability(
            data, k, n_boot=20, base_seed=SEED + 3)
    print(f"[{year} {subject}] 30-start: rel_ll_gain={rel_gain:.2e} "
          f"ARI={ari:.3f}" + (f" extboot={res['extended_bootstrap']['ari_mean']:.3f}"
                              if "extended_bootstrap" in res else ""))
    return res


def main() -> None:
    only = sys.argv[1:] or None
    units = [u for u in UNITS if not only or f"{u[0]}_{u[1]}" in only]

    # 1. posterior weighting (fast, serial)
    frames = [posterior_weighting_check(y, s) for y, s in units]
    comp = pd.concat(frames, ignore_index=True)
    comp["delta"] = (comp["smd_posterior"] - comp["smd_hard"]).abs()
    comp.to_csv(OUT_RESTRICTED / "robustness_posterior_weighting.csv",
                index=False)
    both = comp.dropna(subset=["smd_hard", "smd_posterior"])
    summary_pw = {
        "n_contrasts": int(len(both)),
        "corr_hard_vs_posterior": round(float(
            both["smd_hard"].corr(both["smd_posterior"])), 4),
        "median_abs_delta": round(float(both["delta"].median()), 4),
        "p95_abs_delta": round(float(both["delta"].quantile(0.95)), 4),
        "max_abs_delta": round(float(both["delta"].max()), 4),
        "n_sign_flips_among_large": int(((np.sign(both["smd_hard"])
                                          != np.sign(both["smd_posterior"]))
                                         & (both["smd_hard"].abs() > 0.2)).sum()),
    }
    print("posterior-weighting:", summary_pw)

    # 2/3. multi-start + extended bootstrap (parallel over units)
    with ProcessPoolExecutor(max_workers=min(11, len(units))) as ex:
        ms = list(ex.map(multistart_check, units))
    pd.DataFrame([{k: v for k, v in r.items() if k != "extended_bootstrap"}
                  for r in ms]).to_csv(
        OUT_RESTRICTED / "robustness_multistart.csv", index=False)

    write_json(OUT_RESTRICTED / "15_robustness_run.json", {
        "posterior_weighting": summary_pw,
        "multistart": ms,
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
