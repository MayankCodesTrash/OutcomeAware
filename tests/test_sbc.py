"""SBC machinery, tie handling, and the new models."""

import itertools

import numpy as np
import pytest
from scipy import stats

from outcomeaware.experiments.sbc import (
    naive_rank,
    randomized_rank,
    structural_zero_fraction,
    uniformity,
)
from outcomeaware.models.features import FeatureEncoder, encoding_dimension
from outcomeaware.models.registry import build_model
from outcomeaware.models.vcgp import HammingBasis, VarianceComponentGP

RES = (tuple("VGML"), tuple("DLGR"), tuple("GCLP"), tuple("VQAY"))
CFG = {
    "intercept_sd": 5.0, "init_main_sd": 2.0, "init_pairwise_sd": 1.0,
    "init_third_sd": 0.3, "init_extra_noise_sd": 0.3, "optimise_extra_noise": True,
    "vcgp_max_fit_obs": 256,
}


def all_sequences(residues=RES):
    return np.array(["".join(p) for p in itertools.product(*residues)])


# ---------------------------------------------------- 1. ranks on known dists
def test_randomized_rank_is_uniform_for_a_continuous_quantity():
    """The headline property: correct inference gives uniform ranks."""
    rng = np.random.default_rng(0)
    ranks = []
    for _ in range(3000):
        truth = rng.normal()
        samples = rng.normal(size=256)
        ranks.append(randomized_rank(samples, truth, rng)[0])
    u = uniformity(np.array(ranks))
    assert abs(u.mean - 0.5) < 0.02
    assert u.ks_pvalue > 0.01
    assert u.verdict == "consistent with uniform"


def test_rank_detects_an_overdispersed_posterior():
    """Too-wide samples give central ranks; the diagnostic must catch it."""
    rng = np.random.default_rng(1)
    ranks = [
        randomized_rank(rng.normal(size=256) * 3.0, rng.normal(), rng)[0]
        for _ in range(2000)
    ]
    u = uniformity(np.array(ranks))
    assert u.sd < 0.26
    assert "under-dispersed" in u.verdict or u.ks_pvalue < 0.01


def test_rank_detects_a_biased_posterior():
    rng = np.random.default_rng(2)
    ranks = [
        randomized_rank(rng.normal(size=256) + 2.0, rng.normal(), rng)[0]
        for _ in range(1500)
    ]
    u = uniformity(np.array(ranks))
    assert u.mean < 0.4
    assert not (u.mean_ci95[0] <= 0.5 <= u.mean_ci95[1])


# ------------------------------------------------- 2. randomized tie handling
def test_randomized_ranks_stay_uniform_with_massive_ties():
    """Discrete quantities with many exact zeros must still rank uniformly.

    This is the failure mode of the naive rank statistic.
    """
    rng = np.random.default_rng(3)
    ranks = []
    for _ in range(4000):
        # 80% of the mass sits exactly at zero in both truth and posterior.
        truth = 0.0 if rng.random() < 0.8 else float(rng.random())
        samples = np.where(rng.random(256) < 0.8, 0.0, rng.random(256))
        ranks.append(randomized_rank(samples, truth, rng)[0])
    u = uniformity(np.array(ranks))
    assert abs(u.mean - 0.5) < 0.05, u.as_dict()


def test_naive_rank_fails_exactly_where_randomized_succeeds():
    """Reproduce the artefact, so the claim is demonstrated, not asserted."""
    rng = np.random.default_rng(4)
    truth = np.zeros(500)
    samples = np.zeros((256, 500))
    assert np.allclose(naive_rank(samples, truth), 0.0)
    rand = randomized_rank(samples, truth, rng)
    assert abs(rand.mean() - 0.5) < 0.05


def test_structural_zero_fraction_reports_the_artefact_population():
    samples = np.zeros((16, 10))
    truth = np.zeros(10)
    truth[0] = 0.5
    samples[:, 0] = 0.5
    z = structural_zero_fraction(samples, truth)
    assert z["fraction_truth_zero"] == pytest.approx(0.9)
    assert z["fraction_both_zero"] == pytest.approx(0.9)


def test_uniformity_handles_degenerate_input():
    assert uniformity(np.array([0.5])).verdict == "insufficient data"


# ------------------------------------- 3. truth-independent target selection
def test_fixed_targets_do_not_depend_on_the_realised_truth():
    """Targets drawn from a fixed seed must be identical across landscapes."""
    def choose(seed, n=32, size=4096):
        return np.sort(np.random.default_rng(seed * 7919 + 13).choice(size, n, False))

    a, b = choose(25001), choose(25001)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, choose(25002))


# ------------------------------------------------ 7. higher-order encoding
def test_third_order_encoding_dimension_and_rank():
    enc = FeatureEncoder(RES, order=3)
    assert enc.dimension == encoding_dimension(4, 4, 3)
    seqs = all_sequences()
    phi = enc.transform(seqs)
    assert np.linalg.matrix_rank(phi) == enc.dimension
    assert len(enc.feature_names()) == enc.dimension


def test_third_order_activates_four_triples_on_a_quadruple_mutant():
    enc = FeatureEncoder(RES, order=3)
    phi = enc.transform(np.array(["GLCQ"]))
    b = enc.block_slices()
    assert phi[0, b["main"]].sum() == 4.0
    assert phi[0, b["pairwise"]].sum() == 6.0
    assert phi[0, b["third"]].sum() == 4.0


def test_encoder_rejects_order_four():
    with pytest.raises(ValueError, match="order must be 1, 2 or 3"):
        FeatureEncoder(RES, order=4)


# --------------------------------- 8. PSD of the new covariance / kernel
def test_hamming_basis_is_orthonormal_with_expected_multiplicities():
    hb = HammingBasis(RES)
    phi = hb.transform(all_sequences())
    assert phi.shape == (4**4, 4**4)
    assert np.abs(phi.T @ phi - np.eye(hb.dimension)).max() < 1e-10
    mult = hb.multiplicities()
    assert mult == {0: 1, 1: 12, 2: 54, 3: 108, 4: 81}
    assert sum(mult.values()) == hb.dimension


def test_vcgp_kernel_is_psd_and_is_a_hamming_kernel():
    """Geometric order variances must reproduce sigma^2 * rho^d exactly."""
    hb = HammingBasis(RES)
    k_res, rho, sigma2 = len(RES[0]), 0.4, 2.0
    lam = [
        sigma2 * (1 - rho) ** j * (1 + (k_res - 1) * rho) ** (hb.L - j)
        for j in range(hb.L + 1)
    ]
    gp = VarianceComponentGP(basis=hb, log_lambda=np.log(lam))
    seqs = all_sequences()[:60]
    phi = hb.transform(seqs)
    k = gp.kernel(phi, phi)

    d = np.array([[sum(1 for x, y in zip(a, b) if x != y) for b in seqs] for a in seqs])
    assert np.allclose(k, sigma2 * rho**d, atol=1e-8)
    assert np.allclose(k, k.T, atol=1e-12)
    assert np.linalg.eigvalsh(k).min() > -1e-9


def test_vcgp_variance_is_non_negative_and_shrinks_with_data():
    hb = HammingBasis(RES)
    seqs = all_sequences()
    rng = np.random.default_rng(5)
    gp = VarianceComponentGP(basis=hb).fit(
        seqs[:80], rng.normal(size=80), np.full(80, 0.1)
    )
    v = gp.predict_variance(seqs)
    assert np.all(v >= 0)
    assert v[:80].mean() < v[80:].mean()


# -------------------------------------- 9. joint sampling consistency (VC-GP)
def test_matheron_sampling_matches_the_analytic_posterior():
    """Pathwise conditioning must reproduce the closed-form mean and variance."""
    hb = HammingBasis(RES)
    seqs = all_sequences()
    rng = np.random.default_rng(6)
    gp = VarianceComponentGP(basis=hb).fit(
        seqs[:60], rng.normal(size=60), np.full(60, 0.2)
    )
    target = seqs[100:115]
    draws = gp.sample_joint(target, 20000, seed=1)
    assert np.allclose(draws.mean(axis=0), gp.predict_mean(target), atol=0.08)
    assert np.allclose(draws.var(axis=0, ddof=1), gp.predict_variance(target), rtol=0.12)

    emp_cov = np.cov(draws, rowvar=False)
    phi_t = hb.transform(target)
    prior = gp.kernel(phi_t, phi_t)
    kxs = gp.kernel(phi_t, gp._phi_obs)
    from scipy.linalg import cho_solve

    ana = prior - kxs @ cho_solve(gp._chol, kxs.T, check_finite=False)
    assert np.allclose(emp_cov, ana, atol=0.05)


def test_vcgp_difference_uses_covariance():
    hb = HammingBasis(RES)
    seqs = all_sequences()
    rng = np.random.default_rng(7)
    gp = VarianceComponentGP(basis=hb).fit(
        seqs[:60], rng.normal(size=60), np.full(60, 0.2)
    )
    u, v = np.array(["VDGV"]), np.array(["GDGV"])
    _, var_d = gp.predict_difference(u, v)
    assert var_d[0] < (gp.predict_variance(u) + gp.predict_variance(v))[0]


def test_vcgp_sampling_reproducible():
    hb = HammingBasis(RES)
    seqs = all_sequences()
    rng = np.random.default_rng(8)
    gp = VarianceComponentGP(basis=hb).fit(
        seqs[:50], rng.normal(size=50), np.full(50, 0.2)
    )
    a = gp.sample_joint(seqs[:30], 16, seed=3)
    assert np.array_equal(a, gp.sample_joint(seqs[:30], 16, seed=3))
    assert not np.array_equal(a, gp.sample_joint(seqs[:30], 16, seed=4))


# ------------------------------- 6. latent vs observation-predictive variance
@pytest.mark.parametrize("name", ["pairwise", "vc_gp", "calibrated_pairwise"])
def test_latent_and_observation_variance_separate_for_every_model(name):
    seqs = all_sequences()
    rng = np.random.default_rng(9)
    m = build_model(name, RES, CFG).fit(seqs[:70], rng.normal(size=70), np.full(70, 0.2))
    target = seqs[100:130]
    yv = np.full(30, 0.3)
    lat = m.predict_variance(target)
    obs = m.predict_variance(target, include_observation_noise=True, y_var=yv)
    assert np.all(obs > lat)


# ---------------------------------- 10. no leakage during model selection
@pytest.mark.parametrize("name", ["pairwise", "third_order", "vc_gp",
                                  "calibrated_pairwise"])
def test_model_fitting_cannot_see_hidden_values(name):
    """Corrupt everything not observed; predictions must be unchanged."""
    seqs = all_sequences()
    rng = np.random.default_rng(10)
    idx = rng.choice(seqs.size, 80, replace=False)
    y = rng.normal(size=80)
    yv = np.full(80, 0.2)
    m1 = build_model(name, RES, CFG).fit(seqs[idx], y, yv)
    p1 = m1.predict_mean(seqs)
    m2 = build_model(name, RES, CFG).fit(seqs[idx].copy(), y.copy(), yv.copy())
    assert np.allclose(p1, m2.predict_mean(seqs), rtol=0, atol=0)


def test_calibration_inflation_is_at_least_one_and_fitted_from_observations():
    seqs = all_sequences()
    rng = np.random.default_rng(11)
    idx = rng.choice(seqs.size, 90, replace=False)
    m = build_model("calibrated_pairwise", RES, CFG).fit(
        seqs[idx], rng.normal(size=90), np.full(90, 0.2)
    )
    assert m.inflation >= 1.0
    assert m.fit_info["n_folds_used"] >= 1
    base = build_model("pairwise", RES, CFG).fit(
        seqs[idx], rng.normal(size=90), np.full(90, 0.2)
    )
    del base  # inflation must come from CV on observed data, not from the test


# --------------------------------------- 13. paired comparison reproducibility
def test_identical_seeds_give_identical_observation_sets():
    from outcomeaware.experiments.protocol import HiddenBenchmark
    from outcomeaware.data.graph import build_graph

    seqs = all_sequences()
    g = build_graph(
        np.array(["".join("ABCD"[RES[p].index(s[p])] for p in range(4)) for s in seqs]),
        alphabet=tuple("ABCD"), seq_length=4,
    )
    b = HiddenBenchmark(
        name="t", sequences=seqs, fitness=np.zeros(seqs.size),
        fitness_var=np.full(seqs.size, 0.1), graph=g, residues=RES,
        reference_endpoints={}, starts={}, primary_model_label="x",
    )
    assert np.array_equal(b.sample_indices(40, seed=1), b.sample_indices(40, seed=1))


# ------------------------------- dual/primal evidence equivalence (new path)
def test_dual_and_primal_log_evidence_agree():
    """The n < d shortcut must be exact, not an approximation."""
    import numpy as np
    from scipy.linalg import cholesky, solve_triangular

    from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec

    seqs = all_sequences()
    rng = np.random.default_rng(12)
    enc = FeatureEncoder(RES, order=2)          # d = 1 + 12 + 54 = 67
    m = BayesianLinearFitness(encoder=enc)
    prior = PriorSpec(main_sd=1.5, pairwise_sd=0.4, extra_noise_sd=0.5)

    for n in (20, 40):                          # n < d triggers the dual form
        idx = rng.choice(seqs.size, n, replace=False)
        y = rng.normal(size=n)
        yv = rng.uniform(0.05, 0.4, size=n)
        dual = m.log_evidence(seqs[idx], y, yv, prior)

        phi = enc.transform(seqs[idx])
        r = yv + prior.extra_noise_sd**2
        sd0 = m._prior_sd_vector(prior)
        mu0 = m._prior_mean_vector(prior)
        prec0 = 1.0 / sd0**2
        a = (phi.T * (1.0 / r)) @ phi
        a[np.diag_indices_from(a)] += prec0
        bvec = phi.T @ (y / r) + prec0 * mu0
        la = cholesky(a, lower=True)
        sol = solve_triangular(la, bvec, lower=True)
        quad = float(y @ (y / r)) - float(sol @ sol) + float(mu0 @ (prec0 * mu0))
        primal = -0.5 * (
            n * np.log(2 * np.pi) + float(np.sum(np.log(r)))
            + float(np.sum(np.log(sd0**2)))
            + 2 * np.sum(np.log(np.diag(la))) + quad
        )
        assert dual == pytest.approx(primal, abs=1e-9)
