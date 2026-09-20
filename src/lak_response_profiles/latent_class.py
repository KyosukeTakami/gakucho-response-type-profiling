"""Latent class analysis for categorical response-type indicators (spec §6.3).

Mixture of multinomials fitted by EM with missing-at-random handling (missing
cells contribute nothing to the likelihood). Works both for the main analysis
(categories = question-local type_id) and the binary baseline (categories =
correct/incorrect), so the comparison in spec §8.1 uses one code path.

Zero-frequency categories are regularised with a small Dirichlet prior
(alpha), recorded in the fit metadata (spec §6.3 note). Class labels are NOT
auto-named; downstream reporting uses neutral 'Profile k' names.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- #
# Data encoding
# --------------------------------------------------------------------------- #
@dataclass
class EncodedData:
    codes: np.ndarray          # (N, J) int16, -1 = missing
    n_categories: np.ndarray   # (J,)
    item_ids: list[str]
    category_values: list[np.ndarray]  # per item: original local_type_id values
    student_ids: np.ndarray


def encode(wide: pd.DataFrame) -> EncodedData:
    """Encode a students x items matrix of local_type_id into contiguous codes."""
    codes = np.full(wide.shape, -1, dtype=np.int16)
    cats: list[np.ndarray] = []
    for j, col in enumerate(wide.columns):
        v = wide[col].to_numpy(dtype=float)
        obs = ~np.isnan(v)
        uniq = np.unique(v[obs]).astype(int)
        lookup = {u: i for i, u in enumerate(uniq)}
        codes[obs, j] = [lookup[int(x)] for x in v[obs]]
        cats.append(uniq)
    return EncodedData(
        codes=codes,
        n_categories=np.array([len(c) for c in cats], dtype=np.int32),
        item_ids=list(wide.columns),
        category_values=cats,
        student_ids=wide.index.to_numpy(),
    )


# --------------------------------------------------------------------------- #
# EM
# --------------------------------------------------------------------------- #
@dataclass
class LCAFit:
    k: int
    log_likelihood: float
    pi: np.ndarray                      # (K,)
    theta: list[np.ndarray]             # per item: (K, C_j)
    responsibilities: np.ndarray | None  # (N, K) — dropped when persisting
    n_params: int
    bic: float
    icl: float
    entropy_r2: float                   # relative entropy (1 = perfect sep.)
    class_shares: np.ndarray
    n_iter: int
    converged: bool
    seed: int
    alpha: float
    item_ids: list[str] = field(default_factory=list)
    category_values: list[np.ndarray] = field(default_factory=list)


def _log_resp(codes, pi, theta):
    """Unnormalised log responsibilities (N, K). float32 accumulation: the
    per-response log-probabilities are O(1) magnitude, so float32 keeps ~6
    significant digits on sums over <=120 items — ample for EM."""
    n, j_items = codes.shape
    k = pi.shape[0]
    lr = np.tile(np.log(pi).astype(np.float32), (n, 1))
    for j in range(j_items):
        x = codes[:, j]
        obs = x >= 0
        lt = np.log(theta[j]).astype(np.float32)   # (K, C_j)
        lr[obs] += lt[:, x[obs]].T
    return lr


def fit_em(data: EncodedData, k: int, *, seed: int = 0, alpha: float = 0.1,
           max_iter: int = 150, tol: float = 1e-6,
           sample_weight: np.ndarray | None = None) -> LCAFit:
    rng = np.random.default_rng(seed)
    codes = data.codes
    n, j_items = codes.shape
    w = (np.ones(n) if sample_weight is None
         else np.asarray(sample_weight, dtype=float))
    wsum = w.sum()

    # init: random soft assignment
    r = rng.dirichlet(np.ones(k), size=n)
    pi = np.full(k, 1.0 / k)
    theta = [np.full((k, c), 1.0 / c) for c in data.n_categories]

    ll_old = -np.inf
    converged = False
    onehot_cache = []
    for j in range(j_items):
        x = codes[:, j]
        obs = x >= 0
        onehot_cache.append((x, obs))

    for it in range(max_iter):
        # M-step
        rw = r * w[:, None]
        pi = rw.sum(axis=0) / wsum
        pi = np.clip(pi, 1e-12, None)
        pi /= pi.sum()
        for j in range(j_items):
            x, obs = onehot_cache[j]
            c = data.n_categories[j]
            counts = np.zeros((k, c))
            rw_obs = rw[obs]
            np.add.at(counts.T, x[obs], rw_obs)   # counts[k,c] += r_nk
            denom = rw_obs.sum(axis=0)[:, None] + c * alpha
            theta[j] = (counts + alpha) / denom

        # E-step
        lr = _log_resp(codes, pi, theta)
        m = lr.max(axis=1, keepdims=True)
        p = np.exp(lr - m)
        s = p.sum(axis=1, keepdims=True)
        r = p / s
        ll = float((w * (np.log(s[:, 0]) + m[:, 0])).sum())
        if abs(ll - ll_old) < tol * abs(ll):
            converged = True
            ll_old = ll
            break
        ll_old = ll

    n_params = (k - 1) + int(k * (data.n_categories - 1).sum())
    bic = -2 * ll_old + n_params * np.log(wsum)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = float(-(np.where(r > 0, r * np.log(r), 0.0) * w[:, None]).sum())
    icl = bic + 2 * ent
    entropy_r2 = 1.0 - ent / (wsum * np.log(k)) if k > 1 else 1.0
    return LCAFit(
        k=k, log_likelihood=ll_old, pi=pi, theta=theta, responsibilities=r,
        n_params=n_params, bic=bic, icl=icl, entropy_r2=entropy_r2,
        class_shares=(r * w[:, None]).sum(axis=0) / wsum,
        n_iter=it + 1, converged=converged, seed=seed, alpha=alpha,
        item_ids=data.item_ids, category_values=data.category_values,
    )


def fit_best(data: EncodedData, k: int, *, n_starts: int = 5,
             base_seed: int = 20250723, **kw) -> LCAFit:
    fits = [fit_em(data, k, seed=base_seed + 1000 * s, **kw)
            for s in range(n_starts)]
    return max(fits, key=lambda f: f.log_likelihood)


# --------------------------------------------------------------------------- #
# Class matching / stability
# --------------------------------------------------------------------------- #
def match_classes(theta_a: list[np.ndarray], theta_b: list[np.ndarray],
                  pi_a=None, pi_b=None) -> np.ndarray:
    """Hungarian match of B's classes onto A's using mean L1 distance between
    concatenated item-category profiles. Returns perm such that B[perm[k]]≈A[k]."""
    a = np.concatenate([t for t in theta_a], axis=1)
    b = np.concatenate([t for t in theta_b], axis=1)
    k = a.shape[0]
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            cost[i, j] = np.abs(a[i] - b[j]).mean()
    _, perm = linear_sum_assignment(cost)
    return perm


def seed_stability(data: EncodedData, k: int, *, n_seeds: int = 5,
                   base_seed: int = 777, **kw) -> dict:
    """Refit with different seeds; report pairwise adjusted Rand index of hard
    assignments (aggregate-only output)."""
    from sklearn.metrics import adjusted_rand_score

    fits = [fit_em(data, k, seed=base_seed + 13 * s, **kw)
            for s in range(n_seeds)]
    hard = [f.responsibilities.argmax(axis=1) for f in fits]
    aris = [adjusted_rand_score(hard[i], hard[j])
            for i in range(n_seeds) for j in range(i + 1, n_seeds)]
    return {"k": k, "n_seeds": n_seeds,
            "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))}


def bootstrap_stability(data: EncodedData, k: int, *, n_boot: int = 5,
                        base_seed: int = 4242, **kw) -> dict:
    """Bootstrap-refit stability: ARI between the full-data solution and each
    bootstrap solution evaluated on the full sample."""
    from sklearn.metrics import adjusted_rand_score

    full = fit_best(data, k, n_starts=3, base_seed=base_seed, **kw)
    hard_full = full.responsibilities.argmax(axis=1)
    rng = np.random.default_rng(base_seed)
    n = data.codes.shape[0]
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = EncodedData(codes=data.codes[idx],
                           n_categories=data.n_categories,
                           item_ids=data.item_ids,
                           category_values=data.category_values,
                           student_ids=data.student_ids[idx])
        bf = fit_em(boot, k, seed=base_seed + 97 * b, **kw)
        lr = _log_resp(data.codes, bf.pi, bf.theta)
        hard_b = lr.argmax(axis=1)
        aris.append(adjusted_rand_score(hard_full, hard_b))
    return {"k": k, "n_boot": n_boot,
            "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))}


def posterior_for(data: EncodedData, fit: LCAFit) -> np.ndarray:
    """Posterior class probabilities for (possibly new) data under a fit."""
    lr = _log_resp(data.codes, fit.pi, fit.theta)
    m = lr.max(axis=1, keepdims=True)
    p = np.exp(lr - m)
    return p / p.sum(axis=1, keepdims=True)


def heldout_loglik(data: EncodedData, fit: LCAFit) -> float:
    """Mean per-observed-response predictive log-likelihood on held-out data."""
    lr = _log_resp(data.codes, fit.pi, fit.theta)
    m = lr.max(axis=1, keepdims=True)
    ll = np.log(np.exp(lr - m).sum(axis=1)) + m[:, 0]
    n_obs = (data.codes >= 0).sum()
    return float(ll.sum() / n_obs)
