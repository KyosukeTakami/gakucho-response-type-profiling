#!/usr/bin/env python3
"""Nominal Response Model per (year, subject) (spec §6.4, script 07).

Outputs (all aggregate): NRM category parameters, category response curves,
EAP theta (secure), and the omission-overdispersion check (is omission
explained by ability alone?). PCM/GPCM are deliberately not fitted: response
types are unordered (spec §4.3) and imposing ordinality is out of scope.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import io, latent_class as lc, nominal_irt as ni, \
    preprocessing as pp

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]


def run_unit(args) -> dict:
    year, subject = args
    taxonomy = pd.read_parquet(
        io.REPO_ROOT / "outputs/restricted/tables/item_response_taxonomy.parquet")
    tax = taxonomy[(taxonomy["year"] == year) & (taxonomy["subject"] == subject)]
    attr = tax.set_index(["item_id", "local_type_id"])[
        ["is_correct", "is_omitted", "is_other"]]

    wide = pp.wide_types(year, subject)
    data = lc.encode(wide)
    fit = ni.fit_nrm(data)

    # parameters
    rows = []
    for j, item in enumerate(fit.item_ids):
        for ci, cat in enumerate(fit.category_values[j]):
            key = (item, int(cat))
            rows.append({
                "year": year, "subject": subject, "item_id": item,
                "local_type_id": int(cat),
                "a": float(fit.a[j][ci]), "b": float(fit.b[j][ci]),
                "is_correct": bool(attr["is_correct"].get(key, False)),
                "is_omitted": bool(attr["is_omitted"].get(key, False)),
                "is_other": bool(attr["is_other"].get(key, False)),
            })
    pd.DataFrame(rows).to_csv(
        OUT_RESTRICTED / f"nrm_params_{year}_{subject}.csv", index=False)

    curves = ni.category_curves(fit)
    curves.insert(0, "subject", subject)
    curves.insert(0, "year", year)
    curves.to_csv(OUT_RESTRICTED / f"nrm_curves_{year}_{subject}.csv",
                  index=False)

    theta = ni.eap_theta_nrm(data, fit)
    pd.DataFrame({"internal_student_id": data.student_ids,
                  "theta_nrm": theta}).to_parquet(
        pp.SECURE_DIR / f"theta_nrm_{year}_{subject}.parquet", index=False)

    omit_lookup = {}
    for j, item in enumerate(data.item_ids):
        omit_lookup[item] = np.array(
            [bool(attr["is_omitted"].get((item, int(c)), False))
             for c in data.category_values[j]])
    over = ni.omission_overdispersion(data, fit, omit_lookup)
    over.update({"year": year, "subject": subject,
                 "nrm_ll": fit.log_likelihood, "nrm_converged": fit.converged,
                 "nrm_iters": fit.n_iter})
    print(f"[{year} {subject}] NRM ll={fit.log_likelihood:.0f} "
          f"iters={fit.n_iter} conv={fit.converged} "
          f"omission dispersion={over['dispersion_ratio']} "
          f"corr(theta,omit)={over['corr_theta_omissions']}")
    return over


def main() -> None:
    only = sys.argv[1:] or None
    units = [u for u in UNITS if not only or f"{u[0]}_{u[1]}" in only]
    with ProcessPoolExecutor(max_workers=min(6, len(units))) as ex:
        results = list(ex.map(run_unit, units))
    pd.DataFrame(results).to_csv(
        OUT_RESTRICTED / "omission_overdispersion.csv", index=False)
    write_json(OUT_RESTRICTED / "07_fit_nominal_irt_run.json", {
        "results": results,
        "meta": run_metadata(inputs=[], configs=[io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
