"""Phase B baselines (spec §6.2): total score, binary-correctness latent
classes, and a binary 2PL IRT model fitted by MML-EM.

The binary LCA reuses latent_class.py (categories = {incorrect, correct}) so
the type-based vs binary comparison shares one code path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def binary_wide(long: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Students x items matrix of correctness (1/0; NaN = not administered)."""
    sub = long[long["subject"] == subject].copy()
    sub["y"] = sub["is_correct_from_type"].astype("boolean").astype("Float64")
    return sub.pivot_table(index="internal_student_id", columns="item_id",
                           values="y", aggfunc="first")


# --------------------------------------------------------------------------- #
# 2PL via MML-EM (Gauss-Hermite-like fixed quadrature on N(0,1))
# --------------------------------------------------------------------------- #
@dataclass
class TwoPLFit:
    a: np.ndarray            # (J,) discriminations
    b: np.ndarray            # (J,) difficulties
    item_ids: list[str]
    log_likelihood: float
    n_iter: int
    converged: bool
    quad_points: np.ndarray
    quad_weights: np.ndarray


def _quadrature(n: int = 41, span: float = 4.5):
    x = np.linspace(-span, span, n)
    w = np.exp(-0.5 * x * x)
    return x, w / w.sum()


def fit_2pl(y: np.ndarray, item_ids: list[str], *, max_iter: int = 100,
            tol: float = 1e-5, n_quad: int = 41) -> TwoPLFit:
    """y: (N, J) float with NaN missing, values 0/1."""
    n, j_items = y.shape
    obs = ~np.isnan(y)
    yz = np.nan_to_num(y, nan=0.0)
    q, wq = _quadrature(n_quad)
    a = np.ones(j_items)
    b = np.zeros(j_items)
    ll_old = -np.inf
    converged = False

    for it in range(max_iter):
        # E-step: log P(y_n | theta_q), computed in student blocks
        zz = np.outer(q, a) - (a * b)[None, :]   # (Q, J)
        p = 1.0 / (1.0 + np.exp(-zz))
        lp, lq = np.log(p), np.log1p(-p)
        loglik_nq = np.zeros((n, len(q)))
        block = 20000
        for s in range(0, n, block):
            e = min(s + block, n)
            yb, ob = yz[s:e], obs[s:e]
            loglik_nq[s:e] = (yb @ lp.T) + ((ob & (yb == 0)) @ lq.T)
        lw = loglik_nq + np.log(wq)[None, :]
        m = lw.max(axis=1, keepdims=True)
        post = np.exp(lw - m)
        norm = post.sum(axis=1, keepdims=True)
        post /= norm
        ll = float((np.log(norm[:, 0]) + m[:, 0]).sum())

        # M-step: per item weighted logistic regression on quadrature nodes
        for jj in range(j_items):
            oj = obs[:, jj]
            pj = post[oj]                      # (n_j, Q)
            n1 = pj.T @ yz[oj, jj]             # expected correct per node (Q,)
            n0 = pj.sum(axis=0) - n1
            aj, bj = a[jj], b[jj]
            for _ in range(20):                # Newton on (a, b)
                eta = aj * (q - bj)
                p = 1.0 / (1.0 + np.exp(-eta))
                w = (n1 + n0) * p * (1 - p)
                r = n1 - (n1 + n0) * p
                g_a = (r * (q - bj)).sum()
                g_b = (-aj * r).sum()
                # Fisher scoring (expected information)
                h_aa = (w * (q - bj) ** 2).sum() + 1e-8
                h_bb = (w * aj ** 2).sum() + 1e-8
                h_ab = -(w * aj * (q - bj)).sum()
                det = h_aa * h_bb - h_ab ** 2
                if det <= 1e-10:
                    break
                da = (g_a * h_bb - g_b * h_ab) / det
                db = (g_b * h_aa - g_a * h_ab) / det
                aj += np.clip(da, -0.5, 0.5)
                bj += np.clip(db, -0.5, 0.5)
                aj = float(np.clip(aj, 0.05, 6.0))
                bj = float(np.clip(bj, -6.0, 6.0))
                if abs(da) < 1e-6 and abs(db) < 1e-6:
                    break
            a[jj], b[jj] = aj, bj

        if abs(ll - ll_old) < tol * abs(ll):
            converged = True
            ll_old = ll
            break
        ll_old = ll

    return TwoPLFit(a=a, b=b, item_ids=item_ids, log_likelihood=ll_old,
                    n_iter=it + 1, converged=converged, quad_points=q,
                    quad_weights=wq)


def eap_theta(y: np.ndarray, fit: TwoPLFit) -> np.ndarray:
    """EAP ability estimates under a fitted 2PL."""
    n = y.shape[0]
    obs = ~np.isnan(y)
    yz = np.nan_to_num(y, nan=0.0)
    q, wq = fit.quad_points, fit.quad_weights
    zz = q[:, None] * fit.a[None, :] - (fit.a * fit.b)[None, :]
    p = 1.0 / (1.0 + np.exp(-zz))
    lp, lq_ = np.log(p), np.log1p(-p)
    theta = np.zeros(n)
    block = 20000
    for s in range(0, n, block):
        e = min(s + block, n)
        yb, ob = yz[s:e], obs[s:e]
        lw = (yb @ lp.T) + ((ob & (yb == 0)) @ lq_.T) + np.log(wq)[None, :]
        m = lw.max(axis=1, keepdims=True)
        w = np.exp(lw - m)
        theta[s:e] = (w @ q) / w.sum(axis=1)
    return theta
