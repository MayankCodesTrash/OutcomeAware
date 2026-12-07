"""posterior coherence."""

import numpy as np
import pytest

from outcomeaware.acquisition.bax import infobax_scores
from outcomeaware.acquisition.engine import (
    SequentialConfig,
    fit_frozen_model,
    run_sequential,
)
from outcomeaware.acquisition.methods import ALL_METHODS
from outcomeaware.acquisition.scoring import sigma_apply
from tests.test_acquisition import CFG, RULE, make_bench


def _model(seed=60, budget=90, mode="coherent_uninflated"):
    bench, start, ref = make_bench(seed)
    idx = bench.sample_indices(budget, seed=seed + 1)
    obs = bench.reveal(idx)
    return bench, start, ref, idx, obs, fit_frozen_model(
        bench, obs, "pairwise", CFG, mode)


# ------------------------------------------- analytic Gaussian conditioning
def test_posterior_matches_the_analytic_conjugate_formulas():
    """Sigma = (diag(s0^-2) + sum phi phi^T / s_i^2)^-1 and the matching mean."""
    bench, _, _, _, obs, model = _model(60)
    base = model.base
    phi = base.encoder.transform(np.asarray(obs.sequences))
    noise = np.asarray(obs.variances) + base.prior.extra_noise_sd ** 2
    prior_var = base._prior_sd_vector() ** 2

    a = np.diag(1.0 / prior_var) + (phi / noise[:, None]).T @ phi
    sigma = np.linalg.inv(a)
    mean = sigma @ ((phi / noise[:, None]).T @ np.asarray(obs.values)
                    + base._prior_mean_vector() / prior_var)

    assert np.allclose(base.parameter_covariance(), sigma, rtol=1e-8, atol=1e-10)
    assert np.allclose(base.parameter_mean, mean, rtol=1e-7, atol=1e-9)


def test_posterior_variances_are_nonnegative_everywhere():
    bench, _, _, _, _, model = _model(61)
    v = model.predict_variance(bench.sequences)
    assert np.all(np.isfinite(v)) and np.all(v > 0)
    sigma = model.base.parameter_covariance()
    assert np.all(np.linalg.eigvalsh(0.5 * (sigma + sigma.T)) > -1e-12)


# ----------------------------- hypothetical update vs actual posterior update
def test_hypothetical_rank_one_update_equals_an_actual_refit():
    """The downdate acquisition relies on must equal conditioning for real."""
    bench, _, _, idx, obs, model = _model(62)
    base = model.base
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    c, u, v = int(rest[0]), int(rest[1]), int(rest[2])

    phi_c = base.encoder.transform(bench.sequences[[c]])[0]
    dphi = (base.encoder.transform(bench.sequences[[v]])[0]
            - base.encoder.transform(bench.sequences[[u]])[0])
    s_c = float(np.mean(obs.variances))

    sig_c = sigma_apply(base, phi_c[:, None])[:, 0]
    before = float(dphi @ sigma_apply(base, dphi[:, None])[:, 0])
    predicted = before - (dphi @ sig_c) ** 2 / (phi_c @ sig_c + s_c
                                                + base.prior.extra_noise_sd ** 2)

    refit = model.refit(
        np.append(np.asarray(obs.sequences), bench.sequences[c]),
        np.append(np.asarray(obs.values), 0.0),      # value must not matter
        np.append(np.asarray(obs.variances), s_c),
    )
    actual = float(dphi @ sigma_apply(refit.base, dphi[:, None])[:, 0])
    assert predicted == pytest.approx(actual, rel=1e-8, abs=1e-12)

    # Gaussian variance updates are value-independent: a different y, same Sigma.
    refit2 = model.refit(
        np.append(np.asarray(obs.sequences), bench.sequences[c]),
        np.append(np.asarray(obs.values), 17.5),
        np.append(np.asarray(obs.variances), s_c),
    )
    assert np.allclose(refit.base.parameter_covariance(),
                       refit2.base.parameter_covariance(), atol=1e-12)


# --------------------------------- sampling consistent with reported covariance
def test_sampling_covariance_matches_the_reported_covariance():
    bench, _, _, _, _, model = _model(63)
    sub = bench.sequences[:12]
    draws = model.sample_joint(sub, 60_000, seed=5)
    phi = model.base.encoder.transform(sub)
    reported = phi @ model.base.parameter_covariance() @ phi.T

    empirical = np.cov(draws, rowvar=False)
    scale = np.sqrt(np.outer(np.diag(reported), np.diag(reported)))
    assert np.allclose(empirical / scale, reported / scale, atol=0.03)
    assert np.allclose(draws.mean(axis=0), model.base.predict_mean(sub), atol=0.05)


# ----------------------------------- no missing or doubled inflation factor
def test_inflation_is_exactly_one_and_readouts_agree():
    """One covariance, read the same way by every path through the code."""
    bench, _, _, _, _, model = _model(64)
    assert model.inflation == 1.0

    sub = bench.sequences[:40]
    phi = model.base.encoder.transform(sub)
    direct = np.einsum("ij,ji->i", phi, sigma_apply(model.base, phi.T))
    assert np.allclose(model.predict_variance(sub), direct, rtol=1e-10)

    # Edge state must read that same covariance, with no extra factor.
    from outcomeaware.acquisition.engine import _edge_state
    from outcomeaware.experiments.trial import directed_edges

    src, dst = directed_edges(bench.graph)
    dphi = (model.base.encoder.transform(bench.sequences[dst])
            - model.base.encoder.transform(bench.sequences[src]))
    active = np.arange(40)
    _, var, _ = _edge_state(model, dphi, active, src.size)
    expect = np.einsum("ij,ji->i", dphi[active],
                       sigma_apply(model.base, dphi[active].T))
    assert np.allclose(var[active], expect, rtol=1e-10)


def test_calibrated_mode_is_available_but_not_the_default():
    bench, _, _, _, obs, _ = _model(65)
    assert SequentialConfig(budget=1, n_rounds=1, seed=0, method="random",
                            model_name="pairwise").posterior_mode == "coherent_uninflated"
    cal = fit_frozen_model(bench, obs, "calibrated_pairwise", CFG,
                           "calibrated_incoherent")
    assert cal.inflation != 1.0
    with pytest.raises(ValueError):
        fit_frozen_model(bench, obs, "pairwise", CFG, "nonsense")


# ------------------------------- every method shares the same initial posterior
def test_all_methods_start_from_an_identical_posterior():
    bench, start, ref = make_bench(66)
    bench.reset_evaluation_log()
    first = None
    for method in ALL_METHODS:
        cfg = SequentialConfig(budget=90, n_rounds=1, seed=67, method=method,
                               model_name="pairwise", n_eval_samples=16,
                               n_traffic_samples=16, n_execution_paths=3)
        r = run_sequential(bench, cfg, CFG, RULE, start, ref)
        assert r["posterior_mode"] == "coherent_uninflated"
        assert r["inflation"] == 1.0
        assert r["candidate_noise"] == "common"
        if first is None:
            first = r["history"][0]["jensen_shannon_nats"]
        assert r["history"][0]["jensen_shannon_nats"] == pytest.approx(first, abs=1e-12)


# ---------------------------------------------------------- leakage guards
@pytest.mark.parametrize("method", ALL_METHODS)
def test_hidden_fitness_and_variance_guards_hold_for_every_method(method):
    bench, start, ref = make_bench(68)
    bench.reset_evaluation_log()
    cfg = SequentialConfig(budget=90, n_rounds=1, seed=69, method=method,
                           model_name="pairwise", n_eval_samples=16,
                           n_traffic_samples=16, n_execution_paths=3)
    clean = run_sequential(bench, cfg, CFG, RULE, start, ref)

    observed = set(map(int, bench.sample_indices(90, seed=69)))
    hidden = np.array([i for i in range(bench.n_nodes) if i not in observed])
    f, v = bench.fitness.copy(), bench.fitness_var.copy()
    bench.fitness[hidden] = np.nan
    bench.fitness_var[hidden] = np.nan
    try:
        poisoned = run_sequential(bench, cfg, CFG, RULE, start, ref)
    finally:
        bench.fitness[:] = f
        bench.fitness_var[:] = v
    assert [p["node"] for p in clean["picks"]] == [p["node"] for p in poisoned["picks"]]


def test_infobax_still_exact_under_the_uninflated_posterior():
    """Guards against the inflation removal breaking the EIG closed form."""
    bench, _, _, idx, obs, model = _model(70)
    base = model.base
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    phi_p = base.encoder.transform(bench.sequences[rest[:20]])
    phi_c = base.encoder.transform(bench.sequences[rest[20:50]])
    s2 = np.full(30, 0.05)
    eig = infobax_scores(base, model.inflation, phi_c, [phi_p], s2)
    v0 = np.array([float(p @ base.parameter_covariance() @ p) for p in phi_c])
    assert np.all(eig > 0)
    assert np.all(eig <= 0.5 * np.log((v0 + s2) / s2) + 1e-6)
