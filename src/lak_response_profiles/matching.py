"""Same-score / same-ability comparisons (spec §6.5, Phase E).

Exact stratification on the integer subject total score (coarsened exact
matching with score as the stratum), then profile-vs-rest comparisons of
outcome features WITHIN strata, pooled across strata. Cluster bootstrap by
pseudo-school for CIs; Benjamini-Hochberg across tests. Descriptive
associations only — never causal language (spec §6.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_smd(df: pd.DataFrame, *, stratum: str, group: str,
                   outcome: str, focal: int, min_stratum_n: int = 20) -> dict:
    """Pooled within-stratum standardized mean difference, focal class vs rest.

    Strata where either side has < min_stratum_n students are dropped.
    Pooling weights: stratum harmonic mean of group sizes (matching-style).
    SD: within-stratum pooled SD, averaged with the same weights.
    """
    d = df[[stratum, group, outcome]].dropna()
    rows = []
    for s, g in d.groupby(stratum):
        a = g.loc[g[group] == focal, outcome]
        b = g.loc[g[group] != focal, outcome]
        if len(a) < min_stratum_n or len(b) < min_stratum_n:
            continue
        va, vb = a.var(ddof=1), b.var(ddof=1)
        n_a, n_b = len(a), len(b)
        sd = np.sqrt(((n_a - 1) * va + (n_b - 1) * vb) / (n_a + n_b - 2))
        w = 2 * n_a * n_b / (n_a + n_b)
        rows.append((float(a.mean() - b.mean()), float(sd), float(w),
                     n_a, n_b))
    if not rows:
        return {"smd": np.nan, "n_focal": 0, "n_rest": 0, "n_strata": 0,
                "diff": np.nan}
    diffs, sds, ws, nas, nbs = map(np.array, zip(*rows))
    pooled_diff = float((diffs * ws).sum() / ws.sum())
    pooled_sd = float((sds * ws).sum() / ws.sum())
    return {"smd": pooled_diff / pooled_sd if pooled_sd > 0 else np.nan,
            "diff": pooled_diff,
            "n_focal": int(nas.sum()), "n_rest": int(nbs.sum()),
            "n_strata": int(len(rows))}


def cluster_bootstrap_smd(df: pd.DataFrame, *, stratum: str, group: str,
                          outcome: str, focal: int, cluster: str,
                          n_boot: int = 200, seed: int = 0,
                          min_stratum_n: int = 20) -> dict:
    """Percentile bootstrap CI for stratified_smd, resampling clusters
    (pseudo-schools) with replacement."""
    point = stratified_smd(df, stratum=stratum, group=group, outcome=outcome,
                           focal=focal, min_stratum_n=min_stratum_n)
    rng = np.random.default_rng(seed)
    clusters = df[cluster].dropna().unique()
    by_cluster = dict(tuple(df.groupby(cluster)))
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(clusters, size=len(clusters), replace=True)
        boot = pd.concat([by_cluster[c] for c in pick], ignore_index=True)
        r = stratified_smd(boot, stratum=stratum, group=group,
                           outcome=outcome, focal=focal,
                           min_stratum_n=min_stratum_n)
        if np.isfinite(r["smd"]):
            stats.append(r["smd"])
    if len(stats) >= 20:
        lo, hi = np.percentile(stats, [2.5, 97.5])
        se = float(np.std(stats, ddof=1))
        z = point["smd"] / se if se > 0 else np.nan
        from scipy.stats import norm
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
    else:
        lo = hi = se = p = np.nan
    point.update({"ci_lo": float(lo), "ci_hi": float(hi), "se": se,
                  "p_value": p, "n_boot_valid": len(stats)})
    return point


def smd_table_with_bootstrap(df: pd.DataFrame, *, stratum: str, group: str,
                             outcomes: list[str], cluster: str,
                             n_boot: int = 500, seed: int = 0,
                             min_stratum_n: int = 20) -> pd.DataFrame:
    """Vectorised cluster-bootstrap version of stratified_smd for many
    (outcome x focal class) tests at once.

    Aggregates (n, sum, sumsq) per (cluster, stratum, class); a bootstrap draw
    is a multiplicity vector over clusters, so each draw is a single matmul.
    Stratum inclusion (both sides >= min_stratum_n) is fixed at the full-data
    estimate for stability across draws.
    """
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    base = df[[stratum, group, cluster] + outcomes].copy()
    base = base.dropna(subset=[stratum, group, cluster])
    c_codes, _ = pd.factorize(base[cluster])
    s_codes, s_vals = pd.factorize(base[stratum], sort=True)
    k_codes, k_vals = pd.factorize(base[group], sort=True)
    n_c, n_s, n_k = c_codes.max() + 1, len(s_vals), len(k_vals)

    rows = []
    for outcome in outcomes:
        y = base[outcome].to_numpy(dtype=float)
        ok = np.isfinite(y)
        a = np.zeros((n_c, n_s, n_k, 3))
        np.add.at(a, (c_codes[ok], s_codes[ok], k_codes[ok], 0), 1.0)
        np.add.at(a, (c_codes[ok], s_codes[ok], k_codes[ok], 1), y[ok])
        np.add.at(a, (c_codes[ok], s_codes[ok], k_codes[ok], 2), y[ok] ** 2)
        flat = a.reshape(n_c, -1)
        full = a.sum(axis=0)                          # (S, K, 3)

        def smds(agg: np.ndarray, strata_mask_by_k: dict) -> np.ndarray:
            out = np.full(n_k, np.nan)
            tot = agg.sum(axis=1)                     # (S, 3)
            for ki in range(n_k):
                f = agg[:, ki, :]                     # (S, 3)
                r = tot - f
                m = strata_mask_by_k[ki]
                if not m.any():
                    continue
                n_a, s_a, ss_a = f[m, 0], f[m, 1], f[m, 2]
                n_b, s_b, ss_b = r[m, 0], r[m, 1], r[m, 2]
                good = (n_a > 1) & (n_b > 1)
                if not good.any():
                    continue
                n_a, s_a, ss_a = n_a[good], s_a[good], ss_a[good]
                n_b, s_b, ss_b = n_b[good], s_b[good], ss_b[good]
                mu_a, mu_b = s_a / n_a, s_b / n_b
                va = np.clip((ss_a - n_a * mu_a ** 2) / (n_a - 1), 0, None)
                vb = np.clip((ss_b - n_b * mu_b ** 2) / (n_b - 1), 0, None)
                sd = np.sqrt(((n_a - 1) * va + (n_b - 1) * vb)
                             / (n_a + n_b - 2))
                w = 2 * n_a * n_b / (n_a + n_b)
                diff = ((mu_a - mu_b) * w).sum() / w.sum()
                psd = (sd * w).sum() / w.sum()
                out[ki] = diff / psd if psd > 0 else np.nan
            return out

        masks = {}
        for ki in range(n_k):
            f = full[:, ki, 0]
            r = full[:, :, 0].sum(axis=1) - f
            masks[ki] = (f >= min_stratum_n) & (r >= min_stratum_n)
        point = smds(full, masks)

        boots = np.full((n_boot, n_k), np.nan)
        for bi in range(n_boot):
            m = np.bincount(rng.integers(0, n_c, n_c), minlength=n_c
                            ).astype(float)
            agg = (m @ flat).reshape(n_s, n_k, 3)
            boots[bi] = smds(agg, masks)

        for ki in range(n_k):
            bs = boots[:, ki]
            bs = bs[np.isfinite(bs)]
            se = float(bs.std(ddof=1)) if len(bs) > 20 else np.nan
            z = point[ki] / se if se and se > 0 else np.nan
            rows.append({
                "outcome": outcome, "class": k_vals[ki],
                "smd": float(point[ki]),
                "ci_lo": float(np.percentile(bs, 2.5)) if len(bs) > 20 else np.nan,
                "ci_hi": float(np.percentile(bs, 97.5)) if len(bs) > 20 else np.nan,
                "se": se,
                "p_value": float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan,
                "n_focal": int(full[masks[ki], ki, 0].sum()),
                "n_rest": int(full[masks[ki]][:, :, 0].sum()
                              - full[masks[ki], ki, 0].sum()),
                "n_strata": int(masks[ki].sum()),
            })
    return pd.DataFrame(rows)


def bh_adjust(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values."""
    p = p.astype(float)
    mask = p.notna()
    q = pd.Series(np.nan, index=p.index)
    pv = p[mask].sort_values()
    m = len(pv)
    ranks = np.arange(1, m + 1)
    qv = pv.to_numpy() * m / ranks
    qv = np.minimum.accumulate(qv[::-1])[::-1]
    q.loc[pv.index] = np.clip(qv, 0, 1)
    return q


def profile_mix_by_band(df: pd.DataFrame, *, band: str, group: str,
                        min_cell: int = 10) -> pd.DataFrame:
    """Class composition within each score band (suppressed, public-safe)."""
    tab = (df.groupby([band, group]).size().rename("n").reset_index())
    tot = tab.groupby(band)["n"].transform("sum")
    tab["share_percent"] = (100 * tab["n"] / tot).round(1)
    tab.loc[tab["n"] < min_cell, ["n", "share_percent"]] = np.nan
    return tab
