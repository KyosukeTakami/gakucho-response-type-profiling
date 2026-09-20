#!/usr/bin/env python3
"""Phase B baselines (spec §6.2, script 05).

Per (year, subject): total-score distribution (restricted), binary-correctness
LCA over K=2..10, and 2PL IRT; EAP theta is appended to the secure student
table as theta_{subject}. Aggregate outputs only.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (baselines as bl, io, latent_class as lc,
                                   preprocessing as pp)

UNITS = [(y, s) for y in ("H27", "H30", "R4", "R7")
         for s in ("LANG", "MATH", "SCI")
         if not (y == "R7" and s == "SCI")]
K_RANGE = range(2, 11)
N_STARTS = 4
SEED = 20250723

_DATA: lc.EncodedData | None = None   # set in parent before fork


def _fit_one(args):
    k, start = args
    return lc.fit_em(_DATA, k, seed=SEED + 1000 * start + k)


def selection_table(fits: dict[int, lc.LCAFit]) -> pd.DataFrame:
    rows = []
    for k, f in sorted(fits.items()):
        rows.append({
            "k": k, "log_likelihood": f.log_likelihood, "n_params": f.n_params,
            "bic": f.bic, "icl": f.icl, "entropy_r2": round(f.entropy_r2, 4),
            "min_class_share": round(float(f.class_shares.min()), 4),
            "converged": f.converged, "n_iter": f.n_iter,
        })
    return pd.DataFrame(rows)


def select_k(table: pd.DataFrame, *, min_share: float = 0.05,
             elbow_rel: float = 0.002) -> int:
    """Smallest K whose BIC improvement over K-1 is the last 'material' one,
    subject to every class holding >= min_share. Material = relative BIC drop
    > elbow_rel. Falls back to BIC-minimum among admissible K."""
    t = table.sort_values("k").reset_index(drop=True)
    admissible = t[t["min_class_share"] >= min_share]
    if admissible.empty:
        return int(t.loc[t["bic"].idxmin(), "k"])
    best = int(admissible.loc[admissible["bic"].idxmin(), "k"])
    chosen = int(admissible["k"].min())
    prev_bic = None
    for _, row in t.iterrows():
        if prev_bic is not None:
            drop = (prev_bic - row["bic"]) / abs(prev_bic)
            if drop > elbow_rel and row["min_class_share"] >= min_share:
                chosen = int(row["k"])
        prev_bic = row["bic"]
    return min(chosen, best)


def run_unit(year: str, subject: str) -> dict:
    global _DATA
    long = pp.load_long(year)
    y = bl.binary_wide(long, subject)
    ymat = y.to_numpy(dtype=float)

    # --- 2PL ---------------------------------------------------------------
    f2 = bl.fit_2pl(ymat, list(y.columns))
    theta = bl.eap_theta(ymat, f2)
    pd.DataFrame({
        "internal_student_id": y.index, "theta": theta,
    }).to_parquet(pp.SECURE_DIR / f"theta_{year}_{subject}.parquet",
                  index=False)
    pd.DataFrame({"item_id": f2.item_ids, "a": f2.a, "b": f2.b}).to_csv(
        OUT_RESTRICTED / f"irt2pl_params_{year}_{subject}.csv", index=False)

    # --- binary LCA ----------------------------------------------------------
    _DATA = lc.encode(y)
    tasks = [(k, s) for k in K_RANGE for s in range(N_STARTS)]
    with ProcessPoolExecutor(max_workers=30) as ex:
        fits = list(ex.map(_fit_one, tasks, chunksize=1))
    best: dict[int, lc.LCAFit] = {}
    for f in fits:
        if f.k not in best or f.log_likelihood > best[f.k].log_likelihood:
            best[f.k] = f
    table = selection_table(best)
    table.insert(0, "subject", subject)
    table.insert(0, "year", year)
    table.to_csv(OUT_RESTRICTED / f"binary_lca_selection_{year}_{subject}.csv",
                 index=False)
    k_sel = select_k(table)
    fsel = best[k_sel]
    hard = fsel.responsibilities.argmax(axis=1)
    pd.DataFrame({
        "internal_student_id": y.index,
        "binary_class": hard,
        "max_posterior": fsel.responsibilities.max(axis=1),
    }).to_parquet(pp.SECURE_DIR / f"binary_lca_{year}_{subject}.parquet",
                  index=False)
    np.savez(io.REPO_ROOT / "outputs/restricted/models" /
             f"binary_lca_{year}_{subject}_K{k_sel}.npz",
             pi=fsel.pi, **{f"theta_{i}": t for i, t in enumerate(fsel.theta)},
             item_ids=np.array(fsel.item_ids))
    print(f"[{year} {subject}] 2PL ll={f2.log_likelihood:.0f} "
          f"binaryLCA K*={k_sel} bic={best[k_sel].bic:.0f} "
          f"entropy={best[k_sel].entropy_r2:.3f}")
    return {"year": year, "subject": subject, "twopl_ll": f2.log_likelihood,
            "binary_k_selected": k_sel}


def main() -> None:
    results = []
    only = sys.argv[1:] or None
    for year, subject in UNITS:
        if only and f"{year}_{subject}" not in only:
            continue
        results.append(run_unit(year, subject))
    write_json(OUT_RESTRICTED / "05_run_baselines_run.json", {
        "results": results,
        "meta": run_metadata(inputs=[], configs=[io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
