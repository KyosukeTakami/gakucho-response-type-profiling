#!/usr/bin/env python3
"""Response-type LCA — first main analysis (spec §6.3, script 06).

Per (year, subject):
  1. fit mixture-of-multinomials over local_type_id, K=2..10, multi-start;
  2. model-selection table (BIC/ICL/entropy/min share/convergence);
  3. select K (BIC + >=5% class-share rule), save parameters, posteriors;
  4. class x item x type probability table + class summaries + most
     discriminative items;
  5. seed & bootstrap stability at the selected K;
  6. held-out comparison vs the binary-correctness LCA: leave-one-item-out
     predictive correctness (log-loss/AUC on the same targets, spec §8.1).

Class names are neutral integers; interpretation happens elsewhere.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from _common import OUT_RESTRICTED, run_metadata, write_json

from lak_response_profiles import (baselines as bl, io, latent_class as lc,
                                   preprocessing as pp)

sys.path.insert(0, str(io.REPO_ROOT / "scripts"))
from importlib import import_module

_b = import_module("05_run_baselines")
selection_table, select_k, UNITS, K_RANGE = (_b.selection_table, _b.select_k,
                                             _b.UNITS, _b.K_RANGE)

import os

N_STARTS = int(os.environ.get("LCA_N_STARTS", "4"))
SEED = 20250723
_DATA: lc.EncodedData | None = None


def _fit_one(args):
    k, start = args
    return lc.fit_em(_DATA, k, seed=SEED + 1000 * start + k)


def loio_correct_prediction(data: lc.EncodedData, fit: lc.LCAFit,
                            correct_lookup: dict[str, np.ndarray]) -> pd.DataFrame:
    """Leave-one-item-out predictive P(correct) per observed response.

    correct_lookup: item_id -> bool mask over that item's category codes
    marking correct categories. Returns per-item log-loss/AUC inputs:
    DataFrame(item_id, y_true, p_hat) — aggregated by caller.
    """
    lr_all = lc._log_resp(data.codes, fit.pi, fit.theta)
    out = []
    for j, item in enumerate(data.item_ids):
        x = data.codes[:, j]
        obs = x >= 0
        if not obs.any():
            continue
        lt = np.log(fit.theta[j])
        lr = lr_all.copy()
        lr[obs] -= lt[:, x[obs]].T          # remove item j's contribution
        m = lr.max(axis=1, keepdims=True)
        p = np.exp(lr - m)
        p /= p.sum(axis=1, keepdims=True)
        cmask = correct_lookup[item]
        p_correct_k = fit.theta[j][:, cmask].sum(axis=1)   # (K,)
        p_hat = p[obs] @ p_correct_k
        y_true = cmask[x[obs]].astype(int)
        out.append(pd.DataFrame({"item_id": item, "y_true": y_true,
                                 "p_hat": p_hat}))
    return pd.concat(out, ignore_index=True)


def run_unit(year: str, subject: str, taxonomy: pd.DataFrame) -> dict:
    global _DATA
    wide = pp.wide_types(year, subject)
    data = lc.encode(wide)

    # ---- model selection ---------------------------------------------------
    _DATA = data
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
    table.to_csv(OUT_RESTRICTED / f"type_lca_selection_{year}_{subject}.csv",
                 index=False)
    k_sel = select_k(table)
    fit = best[k_sel]

    # ---- persist model + posteriors ----------------------------------------
    np.savez(io.REPO_ROOT / "outputs/restricted/models" /
             f"type_lca_{year}_{subject}_K{k_sel}.npz",
             pi=fit.pi, **{f"theta_{i}": t for i, t in enumerate(fit.theta)},
             item_ids=np.array(fit.item_ids),
             **{f"cats_{i}": c for i, c in enumerate(fit.category_values)})
    post = fit.responsibilities
    hard = post.argmax(axis=1)
    pd.DataFrame({
        "internal_student_id": data.student_ids,
        "type_class": hard, "max_posterior": post.max(axis=1),
        **{f"post_{k}": post[:, k] for k in range(k_sel)},
    }).to_parquet(pp.SECURE_DIR / f"type_lca_{year}_{subject}.parquet",
                  index=False)

    # ---- class x item x type probabilities ---------------------------------
    tax = taxonomy[(taxonomy["year"] == year)
                   & (taxonomy["subject"] == subject)]
    attr = tax.set_index(["item_id", "local_type_id"])[
        ["is_correct", "is_omitted", "is_other"]]
    rows = []
    for j, item in enumerate(data.item_ids):
        for ci, cat in enumerate(data.category_values[j]):
            for k in range(k_sel):
                rows.append((item, int(cat), k, fit.theta[j][k, ci]))
    ciy = pd.DataFrame(rows, columns=["item_id", "local_type_id", "class",
                                      "prob"])
    ciy = ciy.join(attr, on=["item_id", "local_type_id"])
    ciy.insert(0, "subject", subject)
    ciy.insert(0, "year", year)
    ciy.to_csv(OUT_RESTRICTED / f"type_lca_profiles_{year}_{subject}.csv",
               index=False)

    # ---- class summaries (model-implied rates) ------------------------------
    summ = (ciy.assign(
        p_corr=ciy["prob"] * ciy["is_correct"].fillna(False),
        p_omit=ciy["prob"] * ciy["is_omitted"].fillna(False),
        p_other=ciy["prob"] * ciy["is_other"].fillna(False))
        .groupby("class")[["p_corr", "p_omit", "p_other"]]
        .sum() / len(data.item_ids))
    summ["share"] = fit.class_shares
    summ["n_students_hard"] = np.bincount(hard, minlength=k_sel)
    summ = summ.reset_index()
    summ.insert(0, "subject", subject)
    summ.insert(0, "year", year)
    summ.to_csv(OUT_RESTRICTED / f"type_lca_class_summary_{year}_{subject}.csv",
                index=False)

    # ---- most discriminative items -----------------------------------------
    disc = []
    pooled_post = fit.class_shares
    for j, item in enumerate(data.item_ids):
        pooled = pooled_post @ fit.theta[j]
        l1 = np.abs(fit.theta[j] - pooled[None, :]).sum(axis=1)
        disc.append({"item_id": item, "max_class_l1": float(l1.max()),
                     "mean_class_l1": float(l1.mean())})
    (pd.DataFrame(disc).sort_values("max_class_l1", ascending=False)
     .to_csv(OUT_RESTRICTED / f"type_lca_discriminative_{year}_{subject}.csv",
             index=False))

    # ---- stability -----------------------------------------------------------
    stab_seed = lc.seed_stability(data, k_sel, n_seeds=5)
    stab_boot = lc.bootstrap_stability(data, k_sel, n_boot=5)

    # ---- held-out comparison vs binary LCA -----------------------------------
    rng = np.random.default_rng(SEED)
    n = data.codes.shape[0]
    test_mask = rng.random(n) < 0.2
    train = lc.EncodedData(data.codes[~test_mask], data.n_categories,
                           data.item_ids, data.category_values,
                           data.student_ids[~test_mask])
    test = lc.EncodedData(data.codes[test_mask], data.n_categories,
                          data.item_ids, data.category_values,
                          data.student_ids[test_mask])
    correct_lookup = {}
    corr_map = attr["is_correct"]
    for j, item in enumerate(data.item_ids):
        cm = np.array([bool(corr_map.get((item, int(c)), False))
                       for c in data.category_values[j]])
        correct_lookup[item] = cm
    fit_tr = lc.fit_best(train, k_sel, n_starts=3, base_seed=SEED + 5)
    pred_type = loio_correct_prediction(test, fit_tr, correct_lookup)

    # binary train/test in the same split & same K
    ymat = np.full(data.codes.shape, np.nan)
    for j, item in enumerate(data.item_ids):
        x = data.codes[:, j]
        obs = x >= 0
        ymat[obs, j] = correct_lookup[item][x[obs]].astype(float)
    # encode the FULL binary matrix once so train/test share category codes
    dfull = lc.encode(pd.DataFrame(ymat, columns=data.item_ids,
                                   index=data.student_ids))
    dtr = lc.EncodedData(dfull.codes[~test_mask], dfull.n_categories,
                         dfull.item_ids, dfull.category_values,
                         dfull.student_ids[~test_mask])
    dte = lc.EncodedData(dfull.codes[test_mask], dfull.n_categories,
                         dfull.item_ids, dfull.category_values,
                         dfull.student_ids[test_mask])
    fit_btr = lc.fit_best(dtr, k_sel, n_starts=3, base_seed=SEED + 6)
    blookup = {item: (dfull.category_values[j] == 1)
               for j, item in enumerate(dfull.item_ids)}
    pred_bin = loio_correct_prediction(dte, fit_btr, blookup)

    def _metrics(pred: pd.DataFrame) -> dict:
        from sklearn.metrics import log_loss, roc_auc_score
        eps = 1e-6
        p = pred["p_hat"].clip(eps, 1 - eps)
        return {"log_loss": float(log_loss(pred["y_true"], p)),
                "auc": float(roc_auc_score(pred["y_true"], p)),
                "n_pred": int(len(pred))}

    comparison = {"type_lca": _metrics(pred_type),
                  "binary_lca": _metrics(pred_bin), "k": k_sel}

    print(f"[{year} {subject}] K*={k_sel} entropy={fit.entropy_r2:.3f} "
          f"minshare={fit.class_shares.min():.3f} "
          f"seedARI={stab_seed['ari_mean']:.3f} bootARI={stab_boot['ari_mean']:.3f} "
          f"LOIO logloss type={comparison['type_lca']['log_loss']:.4f} "
          f"vs binary={comparison['binary_lca']['log_loss']:.4f}")
    return {"year": year, "subject": subject, "k_selected": k_sel,
            "entropy_r2": fit.entropy_r2,
            "class_shares": fit.class_shares.tolist(),
            "seed_stability": stab_seed, "bootstrap_stability": stab_boot,
            "heldout_comparison": comparison}


def main() -> None:
    taxonomy = pd.read_parquet(
        io.REPO_ROOT / "outputs/restricted/tables/item_response_taxonomy.parquet")
    only = sys.argv[1:] or None
    results = []
    for year, subject in UNITS:
        if only and f"{year}_{subject}" not in only:
            continue
        results.append(run_unit(year, subject, taxonomy))
    write_json(OUT_RESTRICTED / "06_fit_response_type_lca_run.json", {
        "results": results,
        "meta": run_metadata(inputs=[], configs=[io.CONFIG_DIR / "analysis.yaml"]),
    })


if __name__ == "__main__":
    main()
