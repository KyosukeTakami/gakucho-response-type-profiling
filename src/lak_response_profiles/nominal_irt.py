"""Nominal Response Model (Bock 1972) by MML-EM (spec §6.4, Phase D).

P(X_j = c | theta) = softmax_c(a_jc * theta + b_jc), reference category
a_j0 = b_j0 = 0. Categories are question-local response types; NO ordinality
is imposed (spec §4.3 — PCM/GPCM are only appropriate where condition counts
give a defensible order, which most type sets do not have).

Also provides the omission-overdispersion check: is a student's omission
count explained by ability alone (binomial given NRM curves at their EAP
theta), or is there person-level omission propensity beyond theta?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .latent_class import EncodedData


@dataclass
class NRMFit:
    a: list[np.ndarray]        # per item (C_j,) slopes, a[0]=0
    b: list[np.ndarray]        # per item (C_j,) intercepts, b[0]=0
    item_ids: list[str]
    category_values: list[np.ndarray]
    log_likelihood: float
    n_iter: int
    converged: bool
    quad_points: np.ndarray
    quad_weights: np.ndarray


def _quadrature(n: int = 41, span: float = 4.5):
    x = np.linspace(-span, span, n)
    w = np.exp(-0.5 * x * x)
    return x, w / w.sum()


def _cat_probs(a: np.ndarray, b: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(Q, C) category probabilities."""
    z = np.outer(q, a) + b[None, :]
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _mstep_item(n_qc: np.ndarray, q: np.ndarray, a: np.ndarray,
                b: np.ndarray, *, n_newton: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Weighted multinomial-logistic M-step for one item.

    n_qc: (Q, C) expected response counts per quadrature node/category.
    Maximises sum_qc n_qc log p_qc over free params (a_c, b_c), c>=1.
    """
    c_n = n_qc.shape[1]
    n_free = c_n - 1
    nq = n_qc.sum(axis=1)                    # (Q,)
    params = np.concatenate([a[1:], b[1:]])
    for _ in range(n_newton):
        a_full = np.concatenate([[0.0], params[:n_free]])
        b_full = np.concatenate([[0.0], params[n_free:]])
        p = _cat_probs(a_full, b_full, q)     # (Q, C)
        resid = n_qc - nq[:, None] * p        # (Q, C)
        g_a = resid[:, 1:].T @ q              # (C-1,)
        g_b = resid[:, 1:].sum(axis=0)
        grad = np.concatenate([g_a, g_b])
        # Fisher information: for categories c,d>=1:
        #   I[(a_c,a_d)] = sum_q nq * q^2 * (p_c delta - p_c p_d), etc.
        pc = p[:, 1:]                         # (Q, C-1)
        w_cd = (np.einsum("q,qc,qd->qcd", nq, pc, pc) * -1
                + np.einsum("q,qc,cd->qcd", nq, pc, np.eye(n_free)))
        i_aa = np.einsum("q,qcd->cd", q * q, w_cd)
        i_ab = np.einsum("q,qcd->cd", q, w_cd)
        i_bb = np.einsum("qcd->cd", w_cd)
        info = np.block([[i_aa, i_ab], [i_ab.T, i_bb]])
        info += np.eye(2 * n_free) * 1e-6
        try:
            step = np.linalg.solve(info, grad)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -1.0, 1.0)
        params = params + step
        params = np.clip(params, -8.0, 8.0)
        if np.abs(step).max() < 1e-7:
            break
    return (np.concatenate([[0.0], params[:n_free]]),
            np.concatenate([[0.0], params[n_free:]]))


def fit_nrm(data: EncodedData, *, max_iter: int = 100, tol: float = 1e-6,
            n_quad: int = 41) -> NRMFit:
    codes = data.codes
    n, j_items = codes.shape
    q, wq = _quadrature(n_quad)
    nq_pts = len(q)
    a = [np.zeros(c) for c in data.n_categories]
    b = [np.zeros(c) for c in data.n_categories]
    # init slopes: order categories by nothing — leave zeros except a slight
    # positive slope on the modal category to break symmetry deterministically.
    for j in range(j_items):
        x = codes[:, j]
        obs = x >= 0
        freq = np.bincount(x[obs], minlength=data.n_categories[j])
        a[j][freq.argmax()] = 0.5

    obs_masks = [(codes[:, j], codes[:, j] >= 0) for j in range(j_items)]
    ll_old, converged = -np.inf, False
    for it in range(max_iter):
        # E-step: posterior over quadrature per student
        log_pq = [np.log(np.clip(_cat_probs(a[j], b[j], q), 1e-12, None))
                  for j in range(j_items)]                     # (Q, C_j)
        loglik_nq = np.zeros((n, nq_pts))
        for j in range(j_items):
            x, obs = obs_masks[j]
            loglik_nq[obs] += log_pq[j][:, x[obs]].T
        lw = loglik_nq + np.log(wq)[None, :]
        m = lw.max(axis=1, keepdims=True)
        post = np.exp(lw - m)
        norm = post.sum(axis=1, keepdims=True)
        post /= norm
        ll = float((np.log(norm[:, 0]) + m[:, 0]).sum())

        # M-step per item
        for j in range(j_items):
            x, obs = obs_masks[j]
            c_n = data.n_categories[j]
            n_qc = np.zeros((nq_pts, c_n))
            np.add.at(n_qc.T, x[obs], post[obs])
            a[j], b[j] = _mstep_item(n_qc, q, a[j], b[j])

        if abs(ll - ll_old) < tol * abs(ll):
            converged = True
            ll_old = ll
            break
        ll_old = ll

    return NRMFit(a=a, b=b, item_ids=data.item_ids,
                  category_values=data.category_values,
                  log_likelihood=ll_old, n_iter=it + 1, converged=converged,
                  quad_points=q, quad_weights=wq)


def eap_theta_nrm(data: EncodedData, fit: NRMFit) -> np.ndarray:
    n = data.codes.shape[0]
    q, wq = fit.quad_points, fit.quad_weights
    loglik_nq = np.zeros((n, len(q)))
    for j in range(len(fit.item_ids)):
        x = data.codes[:, j]
        obs = x >= 0
        lp = np.log(np.clip(_cat_probs(fit.a[j], fit.b[j], q), 1e-12, None))
        loglik_nq[obs] += lp[:, x[obs]].T
    lw = loglik_nq + np.log(wq)[None, :]
    m = lw.max(axis=1, keepdims=True)
    w = np.exp(lw - m)
    return (w @ q) / w.sum(axis=1)


def category_curves(fit: NRMFit, *, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Long table: item_id x local_type_id x theta -> probability."""
    if grid is None:
        grid = np.linspace(-3, 3, 61)
    rows = []
    for j, item in enumerate(fit.item_ids):
        p = _cat_probs(fit.a[j], fit.b[j], grid)   # (G, C)
        for ci, cat in enumerate(fit.category_values[j]):
            for gi, th in enumerate(grid):
                rows.append((item, int(cat), float(th), float(p[gi, ci])))
    return pd.DataFrame(rows, columns=["item_id", "local_type_id", "theta",
                                       "prob"])


def omission_overdispersion(data: EncodedData, fit: NRMFit,
                            omit_lookup: dict[str, np.ndarray]) -> dict:
    """Is omission explained by theta alone?

    Under the NRM, given a student's EAP theta, their omission count over J
    items is a sum of independent Bernoullis with item-specific
    p_j(theta) (omission-category probability). Compares the observed
    person-level variance of omission counts with the model-implied variance
    (aggregate statistics only).
    """
    theta = eap_theta_nrm(data, fit)
    n, j_items = data.codes.shape
    p_omit = np.zeros((n, j_items))
    observed = np.zeros((n, j_items), dtype=bool)
    omitted = np.zeros((n, j_items), dtype=bool)
    for j, item in enumerate(fit.item_ids):
        x = data.codes[:, j]
        obs = x >= 0
        om = omit_lookup[item]
        if not om.any():
            continue
        p = _cat_probs(fit.a[j], fit.b[j], theta)   # (N, C)
        p_omit[:, j] = p[:, om].sum(axis=1)
        observed[:, j] = obs
        omitted[obs, j] = om[x[obs]]
    exp_count = (p_omit * observed).sum(axis=1)
    var_model = (p_omit * (1 - p_omit) * observed).sum(axis=1)
    obs_count = omitted.sum(axis=1)
    resid = obs_count - exp_count
    # dispersion ratio: Var(observed - expected) / mean model variance
    dispersion = float(np.var(resid) / var_model.mean())
    return {
        "n_students": int(n),
        "mean_observed_omissions": float(obs_count.mean()),
        "mean_expected_omissions": float(exp_count.mean()),
        "dispersion_ratio": round(dispersion, 3),
        "corr_theta_omissions": round(float(np.corrcoef(theta, obs_count)[0, 1]), 4),
    }
