"""Analysis-module tests — SYNTHETIC data only (spec §15)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lak_response_profiles import latent_class as lc  # noqa: E402
from lak_response_profiles import matching as mt  # noqa: E402
from lak_response_profiles import semantic_coding as sc  # noqa: E402
from lak_response_profiles.baselines import fit_2pl, eap_theta  # noqa: E402


# --------------------------------------------------------------------------- #
# latent_class
# --------------------------------------------------------------------------- #
def _synthetic_mixture(n=3000, j=8, k=3, seed=7):
    rng = np.random.default_rng(seed)
    pi = np.array([0.5, 0.3, 0.2])
    cats = rng.integers(3, 6, size=j)
    theta = [rng.dirichlet(np.full(c, 0.3), size=k) for c in cats]
    z = rng.choice(k, size=n, p=pi)
    wide = np.zeros((n, j))
    for jj in range(j):
        for kk in range(k):
            m = z == kk
            wide[m, jj] = rng.choice(cats[jj], size=m.sum(),
                                     p=theta[jj][kk])
    df = pd.DataFrame(wide, columns=[f"IT_{jj:02d}" for jj in range(j)])
    df.index = [f"S{i:05d}" for i in range(n)]
    return df, z


def test_lca_recovers_planted_classes():
    wide, z = _synthetic_mixture()
    data = lc.encode(wide)
    fit = lc.fit_best(data, 3, n_starts=4, base_seed=1)
    from sklearn.metrics import adjusted_rand_score
    hard = fit.responsibilities.argmax(axis=1)
    assert adjusted_rand_score(z, hard) > 0.7
    assert fit.converged


def test_lca_handles_missing_cells():
    wide, _ = _synthetic_mixture()
    wide_missing = wide.mask(np.random.default_rng(0).random(wide.shape) < 0.2)
    data = lc.encode(wide_missing)
    fit = lc.fit_em(data, 2, seed=0)
    assert np.isfinite(fit.log_likelihood)
    assert fit.responsibilities.shape == (len(wide), 2)


def test_lca_bic_prefers_true_k():
    wide, _ = _synthetic_mixture(n=4000)
    data = lc.encode(wide)
    bics = {k: lc.fit_best(data, k, n_starts=3, base_seed=2).bic
            for k in (2, 3, 5)}
    assert bics[3] < bics[2]           # K=3 (true) beats underfit


def test_heldout_loglik_finite_on_new_students():
    wide, _ = _synthetic_mixture()
    data = lc.encode(wide)
    fit = lc.fit_em(data, 3, seed=3)
    ll = lc.heldout_loglik(data, fit)
    assert np.isfinite(ll) and ll < 0


# --------------------------------------------------------------------------- #
# 2PL
# --------------------------------------------------------------------------- #
def test_2pl_theta_tracks_ability():
    rng = np.random.default_rng(11)
    n, j = 2000, 12
    th = rng.normal(size=n)
    a = rng.uniform(0.8, 2.0, size=j)
    b = rng.normal(scale=0.8, size=j)
    p = 1 / (1 + np.exp(-a * (th[:, None] - b[None, :])))
    y = (rng.random((n, j)) < p).astype(float)
    fit = fit_2pl(y, [f"I{jj}" for jj in range(j)])
    est = eap_theta(y, fit)
    assert np.corrcoef(est, th)[0, 1] > 0.75


# --------------------------------------------------------------------------- #
# semantic_coding
# --------------------------------------------------------------------------- #
def test_parse_conditions_negation_split():
    met, unmet = sc.parse_conditions(
        "条件①を満たし，条件②を満たさないで解答しているもの")
    assert met == {"①"} and unmet == {"②"}


def test_parse_conditions_all_satisfied():
    met, unmet = sc.parse_conditions("条件①，②，③を満たして解答しているもの")
    assert met == {"①", "②", "③"} and unmet == set()


def test_parse_conditions_letters():
    met, unmet = sc.parse_conditions(
        "(a)についての記述が十分でなく，(b)について記述しているもの。")
    assert met == {"b"} and unmet == {"a"}


def test_type_id_stays_question_local():
    # same local_type_id in two items must produce independent features
    tax = pd.DataFrame([
        {"year": "T", "school_level": "JHS", "subject": "MATH",
         "booklet": "merged", "item_index": i, "question_number": str(i),
         "item_id": f"T_JHS_MATH_{i:02d}", "local_type_id": t,
         "answer_type": at, "is_correct": corr,
         "human_response_rate": 10.0, "is_omitted": t == 0,
         "is_other": t == 99, "n_correct_types": 1,
         "correct_condition": False, "has_examples": False,
         "source_json": "syn"}
        for i, rows in [
            (1, [(1, "条件①，②を満たして解答しているもの", True),
                 (2, "条件①を満たし，条件②を満たさないで解答しているもの", False),
                 (0, "無回答", False)]),
            (2, [(1, "３", False), (2, "４", True), (0, "無解答", False)]),
        ] for t, at, corr in rows
    ])
    sem = sc.build_semantic_taxonomy(tax)
    r1 = sem[(sem.item_id == "T_JHS_MATH_01") & (sem.local_type_id == 2)]
    r2 = sem[(sem.item_id == "T_JHS_MATH_02") & (sem.local_type_id == 2)]
    assert bool(r1["is_partial_credit_like"].iloc[0]) is True
    assert bool(r2["is_partial_credit_like"].iloc[0]) is False
    assert r2["item_format"].iloc[0] == "MC"


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #
def test_stratified_smd_zero_when_no_group_effect():
    rng = np.random.default_rng(5)
    n = 4000
    score = rng.integers(0, 10, n)
    df = pd.DataFrame({
        "score": score,
        "grp": rng.integers(0, 3, n),
        "y": score * 0.5 + rng.normal(size=n),   # outcome depends on score only
        "cl": rng.integers(0, 50, n),
    })
    r = mt.stratified_smd(df, stratum="score", group="grp", outcome="y",
                          focal=0)
    assert abs(r["smd"]) < 0.1


def test_stratified_smd_detects_within_stratum_effect():
    rng = np.random.default_rng(6)
    n = 4000
    score = rng.integers(0, 10, n)
    grp = rng.integers(0, 2, n)
    y = score * 0.5 + (grp == 0) * 0.8 + rng.normal(size=n)
    df = pd.DataFrame({"score": score, "grp": grp, "y": y,
                       "cl": rng.integers(0, 50, n)})
    r = mt.stratified_smd(df, stratum="score", group="grp", outcome="y",
                          focal=0)
    assert r["smd"] > 0.5


def test_bh_adjust_monotone():
    p = pd.Series([0.001, 0.01, 0.02, 0.04, 0.9])
    q = mt.bh_adjust(p)
    assert (q >= p - 1e-12).all() and q.iloc[-1] <= 1.0


def test_profile_mix_suppresses_small_cells():
    df = pd.DataFrame({"band": ["a"] * 100 + ["b"] * 5,
                       "grp": [0] * 100 + [1] * 5})
    tab = mt.profile_mix_by_band(df, band="band", group="grp", min_cell=10)
    small = tab[(tab["band"] == "b")]
    assert small["n"].isna().all()


def test_weighted_smd_matches_hard_when_posterior_binary():
    import importlib, sys as _sys
    _sys.path.insert(0, str(REPO / "scripts"))
    rob = importlib.import_module("15_robustness")
    rng = np.random.default_rng(9)
    n = 3000
    score = rng.integers(0, 8, n)
    grp = rng.integers(0, 2, n)
    y = score * 0.4 + (grp == 0) * 0.6 + rng.normal(size=n)
    df = pd.DataFrame({"score": score, "y": y})
    post = (grp == 0).astype(float)          # degenerate posteriors
    soft = rob.weighted_stratified_smd(df, post, stratum="score", outcome="y")
    hard = mt.stratified_smd(
        pd.DataFrame({"score": score, "grp": grp, "y": y}),
        stratum="score", group="grp", outcome="y", focal=0)["smd"]
    assert abs(soft - hard) < 0.05
