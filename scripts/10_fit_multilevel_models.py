#!/usr/bin/env python3
"""Questionnaire & school-context association models (spec §6.7, Phase G).

Per (year, subject):
  A. Profile membership (one-vs-rest per LCA class) ~ questionnaire scales
     + score + sex + region_size, logistic GLM with CLUSTER-ROBUST SEs by
     pseudo-school (population-averaged; primary specification).
  B. Constructed-response omission count ~ same covariates, binomial GLM with
     cluster-robust SEs (tests H5: omission relates to characteristics beyond
     ability, since score/theta is controlled).
  C. Sensitivity: linear-probability MixedLM with school random intercept for
     the most omission-heavy profile (checks A against school clustering).

The school identifier is the pseudo-school proxy (identical school-
questionnaire vectors); documented as an approximation. All predictors are
z-standardised within unit -> coefficients are per-SD log-odds. Association
language only; no causal claims.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import io, matching as mt, preprocessing as pp, \
    semantic_coding as sc

warnings.filterwarnings("ignore")

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]

GENERAL = ["q_self_efficacy", "q_goal_orientation", "q_planned_study",
           "q_study_time_weekday", "q_reading_time", "q_school_enjoyment"]
SUBJ = {
    "MATH": ["q_math_like", "q_math_understand", "q_math_persist",
             "q_effort_descriptive_math", "q_time_sufficiency_math"],
    "LANG": ["q_lang_like", "q_lang_understand", "q_effort_descriptive_lang",
             "q_time_sufficiency_lang"],
    "SCI": ["q_sci_like", "q_sci_understand", "q_effort_descriptive_sci",
            "q_time_sufficiency_sci"],
}


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def build_frame(year: str, subject: str) -> tuple[pd.DataFrame, list[str]]:
    students = pp.load_students(year).set_index("internal_student_id")
    lca = pd.read_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet"
                          ).set_index("internal_student_id")
    theta = pd.read_parquet(pp.SECURE_DIR / f"theta_{year}_{subject}.parquet"
                            ).set_index("internal_student_id")
    feats = sc.ensure_student_features(year)
    feats = feats[feats["subject"] == subject].set_index("internal_student_id")

    scales = [c for c in GENERAL + SUBJ[subject] if c in students.columns
              and students[c].notna().sum() > 1000]
    df = (students[["school_pseudo_id", "sex", "region_size",
                    f"n_correct_{subject}"] + scales]
          .join(lca[["type_class"]], how="inner")
          .join(theta["theta"], how="left")
          .join(feats[["omission_rate", "cr_omission_rate", "n_items"]],
                how="left"))
    df = df.rename(columns={f"n_correct_{subject}": "score"})
    df = df[df["score"].notna() & df["theta"].notna()]
    df["female"] = (df["sex"] == 2).astype(float)
    df.loc[~df["sex"].isin([1, 2]), "female"] = np.nan
    for c in scales + ["score", "theta"]:
        df["z_" + c] = zscore(pd.to_numeric(df[c], errors="coerce"))
    return df, scales


def fit_profile_models(df: pd.DataFrame, scales: list[str], year: str,
                       subject: str) -> pd.DataFrame:
    rows = []
    preds = ["z_score"] + [f"z_{c}" for c in scales] + ["female"]
    x_all = df[preds + ["type_class", "school_pseudo_id", "region_size"]].dropna()
    x = sm.add_constant(pd.get_dummies(
        x_all[preds + ["region_size"]], columns=["region_size"],
        drop_first=True, dtype=float))
    for k in sorted(x_all["type_class"].unique()):
        y = (x_all["type_class"] == k).astype(float)
        try:
            m = sm.GLM(y, x, family=sm.families.Binomial()).fit(
                cov_type="cluster",
                cov_kwds={"groups": x_all["school_pseudo_id"]})
        except Exception as exc:  # noqa: BLE001
            print(f"  profile model {year} {subject} class{k} failed: {exc}")
            continue
        for name in m.params.index:
            rows.append({
                "year": year, "subject": subject, "model": "profile_ovr",
                "class": int(k), "n": int(len(y)), "share": float(y.mean()),
                "term": name, "coef": float(m.params[name]),
                "se": float(m.bse[name]), "p_value": float(m.pvalues[name]),
            })
    return pd.DataFrame(rows)


def fit_omission_model(df: pd.DataFrame, scales: list[str], year: str,
                       subject: str) -> pd.DataFrame:
    """CR omission share ~ covariates (binomial, cluster-robust)."""
    d = df.copy()
    d["omit_share"] = d["cr_omission_rate"]
    preds = ["z_score", "z_theta"] + [f"z_{c}" for c in scales] + ["female"]
    d = d[preds + ["omit_share", "school_pseudo_id", "region_size",
                   "n_items"]].dropna()
    x = sm.add_constant(pd.get_dummies(
        d[preds + ["region_size"]], columns=["region_size"],
        drop_first=True, dtype=float))
    m = sm.GLM(d["omit_share"], x, family=sm.families.Binomial(),
               var_weights=d["n_items"]).fit(
        cov_type="cluster", cov_kwds={"groups": d["school_pseudo_id"]})
    rows = [{
        "year": year, "subject": subject, "model": "cr_omission_binomial",
        "class": -1, "n": int(len(d)), "share": float(d["omit_share"].mean()),
        "term": name, "coef": float(m.params[name]), "se": float(m.bse[name]),
        "p_value": float(m.pvalues[name]),
    } for name in m.params.index]
    return pd.DataFrame(rows)


def fit_mixed_sensitivity(df: pd.DataFrame, scales: list[str], year: str,
                          subject: str) -> pd.DataFrame:
    """Linear-probability random-intercept model for the most omission-heavy
    profile; reports ICC + key coefficients."""
    prof_omit = df.groupby("type_class")["omission_rate"].mean()
    k = int(prof_omit.idxmax())
    d = df.copy()
    d["y"] = (d["type_class"] == k).astype(float)
    preds = ["z_score"] + [f"z_{c}" for c in scales] + ["female"]
    d = d[["y", "school_pseudo_id"] + preds].dropna()
    formula = "y ~ " + " + ".join(preds)
    m = smf.mixedlm(formula, d, groups=d["school_pseudo_id"]).fit(
        method="lbfgs", maxiter=200)
    icc = float(m.cov_re.iloc[0, 0] / (m.cov_re.iloc[0, 0] + m.scale))
    rows = [{
        "year": year, "subject": subject, "model": "mixed_lpm_omission_profile",
        "class": k, "n": int(len(d)), "share": float(d["y"].mean()),
        "term": t, "coef": float(m.params[t]), "se": float(m.bse[t]),
        "p_value": float(m.pvalues[t]),
    } for t in m.params.index if t != "Group Var"]
    rows.append({"year": year, "subject": subject,
                 "model": "mixed_lpm_omission_profile", "class": k,
                 "n": int(len(d)), "share": float(d["y"].mean()),
                 "term": "ICC_school", "coef": icc, "se": np.nan,
                 "p_value": np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    only = sys.argv[1:] or None
    all_rows = []
    for year, subject in UNITS:
        if only and f"{year}_{subject}" not in only:
            continue
        df, scales = build_frame(year, subject)
        a = fit_profile_models(df, scales, year, subject)
        b = fit_omission_model(df, scales, year, subject)
        c = fit_mixed_sensitivity(df, scales, year, subject)
        res = pd.concat([a, b, c], ignore_index=True)
        all_rows.append(res)
        nsig = int((res.loc[res["term"].str.startswith("z_q_"),
                            "p_value"] < 0.05).sum())
        print(f"[{year} {subject}] models fit; scale terms p<.05: {nsig}")
    res = pd.concat(all_rows, ignore_index=True)
    res["q_bh"] = mt.bh_adjust(res["p_value"])
    res.to_csv(OUT_RESTRICTED / "multilevel_models.csv", index=False)
    write_json(OUT_RESTRICTED / "10_fit_multilevel_models_run.json", {
        "n_rows": int(len(res)),
        "meta": run_metadata(inputs=[], configs=[
            io.CONFIG_DIR / "questionnaire_scales.yaml"]),
    })


if __name__ == "__main__":
    main()
