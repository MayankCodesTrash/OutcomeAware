"""posterior correctness, joint sampling, and noise handling."""

import itertools

import numpy as np
import pytest
from scipy.stats import norm

from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec
from outcomeaware.models.features import FeatureEncoder

RES = (tuple("VGML"), tuple("DLGR"), tuple("GCLP"), tuple("VQAY"))


def all_sequences(residues=RES):
    return np.array(["".join(p) for p in itertools.product(*residues)])


def make(order=2, prior=None):
    enc = FeatureEncoder(RES, order=order)
    return BayesianLinearFitness(encoder=enc, prior=prior or PriorSpec())


def test_posterior_matches_textbook_formula_on_a_small_example():
    """Compare the Cholesky path against the explicit (leakage-free) algebra."""
    rng = np.random.default_rng(0)
    seqs = all_sequences()[:40]
    enc = FeatureEncoder(RES, order=1)
    prior = PriorSpec(intercept_sd=3.0, main_sd=1.5, extra_noise_sd=0.0)
    phi = enc.transform(seqs)
    theta_true = rng.normal(size=enc.dimension)
    yv = rng.uniform(0.05, 0.3, size=seqs.size)
    y = phi @ theta_true + rng.normal(size=seqs.size) * np.sqrt(yv)

    model = BayesianLinearFitness(encoder=enc, prior=prior).fit(seqs, y, yv)

    sd0 = np.empty(enc.dimension)
    b = enc.block_slices()
    sd0[b["intercept"]] = prior.intercept_sd
    sd0[b["main"]] = prior.main_sd
    s0_inv = np.diag(1.0 / sd0**2)
    r_inv = np.diag(1.0 / yv)
    sigma = np.linalg.inv(s0_inv + phi.T @ r_inv @ phi)
    mu = sigma @ (phi.T @ r_inv @ y)

    assert np.allclose(model.parameter_mean, mu, atol=1e-9)
    assert np.allclose(model.parameter_covariance(), sigma, atol=1e-9)


def test_exact_recovery_with_negligible_noise_and_full_design():
    """With the complete design and tiny noise the posterior mean is the truth."""
    rng = np.random.default_rng(1)
    seqs = all_sequences()
    enc = FeatureEncoder(RES, order=2)
    theta = rng.normal(size=enc.dimension)
    y = enc.transform(seqs) @ theta
    model = BayesianLinearFitness(
        encoder=enc, prior=PriorSpec(intercept_sd=1e3, main_sd=1e3, pairwise_sd=1e3)
    ).fit(seqs, y, np.full(seqs.size, 1e-10))
    assert np.allclose(model.predict_mean(seqs), y, atol=1e-6)


def test_posterior_covariance_is_symmetric_psd():
    rng = np.random.default_rng(2)
    seqs = all_sequences()
    sub = rng.choice(seqs.size, 60, replace=False)
    model = make(order=2).fit(seqs[sub], rng.normal(size=60), np.full(60, 0.1))
    cov = model.posterior_covariance(seqs[:150])
    assert np.allclose(cov, cov.T, atol=1e-10)
    w = np.linalg.eigvalsh(cov)
    assert w.min() > -1e-9
    par = model.parameter_covariance()
    assert np.allclose(par, par.T, atol=1e-10)
    assert np.linalg.eigvalsh(par).min() > -1e-9


def test_refuses_to_build_a_huge_dense_covariance():
    rng = np.random.default_rng(3)
    seqs = all_sequences()
    model = make().fit(seqs[:50], rng.normal(size=50), np.full(50, 0.1))
    with pytest.raises(ValueError, match="refusing to build a dense"):
        model.posterior_covariance(np.repeat(seqs, 10)[:2500])


def test_sampled_landscapes_reproduce_the_analytic_covariance():
    """The joint sampler must carry the genotype-to-genotype covariance."""
    rng = np.random.default_rng(4)
    seqs = all_sequences()
    model = make().fit(seqs[:80], rng.normal(size=80), np.full(80, 0.2))
    target = seqs[100:120]
    draws = model.sample_joint(target, 40000, seed=0)
    emp_cov = np.cov(draws, rowvar=False)
    ana_cov = model.posterior_covariance(target)
    assert np.allclose(draws.mean(axis=0), model.predict_mean(target), atol=0.03)
    assert np.allclose(np.diag(emp_cov), model.predict_variance(target), rtol=0.08)
    assert np.allclose(emp_cov, ana_cov, atol=0.02)


def test_difference_variance_uses_covariance_not_marginals():
    """Neighbouring genotypes share features, so marginals would overstate it."""
    rng = np.random.default_rng(5)
    seqs = all_sequences()
    model = make().fit(seqs[:80], rng.normal(size=80), np.full(80, 0.2))
    u, v = np.array(["VDGV"]), np.array(["GDGV"])  # single mutants of each other
    _, var_d = model.predict_difference(u, v)
    marginal_sum = model.predict_variance(u) + model.predict_variance(v)
    assert var_d[0] < marginal_sum[0]


def test_analytic_difference_matches_sampled_difference():
    rng = np.random.default_rng(6)
    seqs = all_sequences()
    model = make().fit(seqs[:80], rng.normal(size=80), np.full(80, 0.2))
    u = seqs[100:110]
    v = seqs[200:210]
    mean, var = model.predict_difference(u, v)
    du = model.sample_joint(u, 20000, seed=1)
    dv = model.sample_joint(v, 20000, seed=1)  # same seed -> same theta draws
    emp = dv - du
    assert np.allclose(emp.mean(axis=0), mean, atol=0.03)
    assert np.allclose(emp.var(axis=0, ddof=1), var, rtol=0.08)

    p_analytic = model.probability_beneficial(u, v)
    p_empirical = (emp > 0).mean(axis=0)
    assert np.allclose(p_analytic, p_empirical, atol=0.02)


def test_probability_beneficial_handles_zero_variance():
    """Degenerate differences must not divide by zero."""
    rng = np.random.default_rng(7)
    seqs = all_sequences()
    model = make().fit(seqs[:50], rng.normal(size=50), np.full(50, 0.1))
    same = seqs[:5]
    p = model.probability_beneficial(same, same)
    assert np.allclose(p, 0.5)  # zero mean, zero variance -> exactly at threshold
    assert np.all(np.isfinite(p))


def test_probability_beneficial_respects_threshold():
    rng = np.random.default_rng(8)
    seqs = all_sequences()
    model = make().fit(seqs[:80], rng.normal(size=80), np.full(80, 0.2))
    u, v = seqs[20:60], seqs[120:160]
    p0 = model.probability_beneficial(u, v, delta=0.0)
    p1 = model.probability_beneficial(u, v, delta=1.0)
    assert np.all(p1 <= p0 + 1e-12)
    mean, var = model.predict_difference(u, v)
    assert np.allclose(p1, norm.cdf((mean - 1.0) / np.sqrt(var)), atol=1e-12)


def test_observation_noise_shrinks_influence():
    """A noisier observation must move the posterior less."""
    seqs = all_sequences()
    obs = seqs[:10]
    y = np.full(10, 5.0)
    quiet = make().fit(obs, y, np.full(10, 1e-4))
    noisy = make().fit(obs, y, np.full(10, 100.0))
    assert abs(quiet.predict_mean(obs).mean() - 5.0) < abs(
        noisy.predict_mean(obs).mean() - 5.0
    )
    assert np.all(quiet.predict_variance(obs) < noisy.predict_variance(obs))


def test_extra_noise_widens_the_posterior():
    rng = np.random.default_rng(9)
    seqs = all_sequences()
    y = rng.normal(size=60)
    a = make(prior=PriorSpec(extra_noise_sd=0.0)).fit(seqs[:60], y, np.full(60, 0.1))
    b = make(prior=PriorSpec(extra_noise_sd=1.0)).fit(seqs[:60], y, np.full(60, 0.1))
    assert np.all(b.predict_variance(seqs[:60]) > a.predict_variance(seqs[:60]))


def test_latent_and_observation_predictive_variance_differ():
    rng = np.random.default_rng(10)
    seqs = all_sequences()
    model = make().fit(seqs[:60], rng.normal(size=60), np.full(60, 0.2))
    target = seqs[100:120]
    yv = np.full(20, 0.3)
    latent = model.predict_variance(target)
    obs = model.predict_variance(target, include_observation_noise=True, y_var=yv)
    assert np.all(obs > latent)
    assert np.allclose(obs - latent, yv + model.prior.extra_noise_sd**2)


def test_sampling_is_reproducible_under_fixed_seed():
    rng = np.random.default_rng(11)
    seqs = all_sequences()
    model = make().fit(seqs[:60], rng.normal(size=60), np.full(60, 0.2))
    a = model.sample_joint(seqs[:50], 32, seed=123)
    b = model.sample_joint(seqs[:50], 32, seed=123)
    c = model.sample_joint(seqs[:50], 32, seed=124)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_batched_sampling_is_consistent():
    rng = np.random.default_rng(12)
    seqs = all_sequences()
    model = make().fit(seqs[:60], rng.normal(size=60), np.full(60, 0.2))
    big = model.sample_joint(seqs[:30], 64, seed=5, batch_size=1024)
    small = model.sample_joint(seqs[:30], 64, seed=5, batch_size=16)
    assert np.allclose(big.mean(axis=0), small.mean(axis=0), atol=0.15)
    assert np.allclose(big.std(axis=0), small.std(axis=0), rtol=0.3)


def test_log_evidence_prefers_the_generating_prior_scale():
    """Evidence maximisation must be able to find the right shrinkage."""
    rng = np.random.default_rng(13)
    seqs = all_sequences()
    enc = FeatureEncoder(RES, order=2)
    blocks = enc.block_slices()
    sd = np.empty(enc.dimension)
    sd[blocks["intercept"]] = 5.0
    sd[blocks["main"]] = 2.0
    sd[blocks["pairwise"]] = 0.1  # strongly shrunk interactions
    theta = rng.normal(size=enc.dimension) * sd
    idx = rng.choice(seqs.size, 200, replace=False)
    yv = np.full(200, 0.04)
    y = enc.transform(seqs[idx]) @ theta + rng.normal(size=200) * 0.2

    model = BayesianLinearFitness(encoder=enc)
    tight = PriorSpec(intercept_sd=5.0, main_sd=2.0, pairwise_sd=0.1, extra_noise_sd=0.0)
    loose = PriorSpec(intercept_sd=5.0, main_sd=2.0, pairwise_sd=5.0, extra_noise_sd=0.0)
    assert model.log_evidence(seqs[idx], y, yv, tight) > model.log_evidence(
        seqs[idx], y, yv, loose
    )

    found = model.fit_hyperparameters(
        seqs[idx], y, yv,
        init=PriorSpec(intercept_sd=5.0, main_sd=2.0, pairwise_sd=1.0),
        optimise_extra_noise=False,
    )
    assert found.pairwise_sd < 1.0


def test_hyperparameter_search_ignores_pairwise_for_main_effects_model():
    """With no pairwise block its scale is unidentifiable and must not move."""
    rng = np.random.default_rng(14)
    seqs = all_sequences()
    enc = FeatureEncoder(RES, order=1)
    model = BayesianLinearFitness(encoder=enc)
    init = PriorSpec(pairwise_sd=1.234)
    found = model.fit_hyperparameters(
        seqs[:80], rng.normal(size=80), np.full(80, 0.2), init=init
    )
    assert found.pairwise_sd == pytest.approx(1.234)


def test_fit_rejects_mismatched_inputs():
    seqs = all_sequences()
    model = make()
    with pytest.raises(ValueError, match="same length"):
        model.fit(seqs[:10], np.zeros(5))
    with pytest.raises(ValueError, match="negative observation variance"):
        model.fit(seqs[:10], np.zeros(10), -np.ones(10))


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        make().predict_mean(all_sequences()[:3])
