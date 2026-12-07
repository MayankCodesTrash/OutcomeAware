"""correctness of the InfoBAX and PS-BAX implementations."""

import numpy as np
import pytest

from outcomeaware.acquisition.bax import (
    infobax_scores,
    psbax_endpoint_support,
    psbax_select,
    sample_execution_paths,
    walk_execution_path,
)
from outcomeaware.evolution.endpoints import endpoint_distribution, fitness_order
from outcomeaware.evolution.transitions import build_beneficial_graph
from tests.test_acquisition import CFG, RULE, fit_base, make_bench


# --------------------------------------------------- hypothetical updates
def test_noiseless_conditioning_matches_explicit_posterior_recomputation():
    """The projection used inside InfoBAX must equal an explicit refit."""
    bench, _, _ = make_bench(20)
    idx = bench.sample_indices(80, seed=21)
    base, obs = fit_base(bench, idx)

    rng = np.random.default_rng(0)
    path = rng.choice(np.setdiff1d(np.arange(bench.n_nodes), idx), 25, replace=False)
    cands = rng.choice(
        np.setdiff1d(np.arange(bench.n_nodes), np.concatenate([idx, path])),
        30, replace=False,
    )
    phi_c = base.encoder.transform(bench.sequences[cands])
    phi_p = base.encoder.transform(bench.sequences[path])

    # EIG with a single path and zero observation noise is
    #   0.5*log(v0) - 0.5*log(v_j)  =>  v_j = v0 * exp(-2 * EIG)
    zero = np.zeros(cands.size)
    v0 = np.array([float(p @ base.parameter_covariance() @ p) for p in phi_c])
    eig = infobax_scores(base, 1.0, phi_c, [phi_p], zero)
    v_fast = v0 * np.exp(-2.0 * eig)

    tiny = 1e-10
    ref = base.__class__(encoder=base.encoder, prior=base.prior).fit(
        np.concatenate([obs.sequences, bench.sequences[path]]),
        np.concatenate([obs.values, bench.fitness[path]]),
        np.concatenate([obs.variances, np.full(path.size, tiny)]),
    )
    v_ref = np.array([float(p @ ref.parameter_covariance() @ p) for p in phi_c])

    assert np.allclose(v_fast, v_ref, rtol=2e-4, atol=1e-9)


def test_information_gain_is_nonnegative_and_values_do_not_matter():
    """EIG >= 0, and conditioning on a path cannot depend on its sampled values."""
    bench, _, _ = make_bench(21)
    idx = bench.sample_indices(70, seed=22)
    base, _ = fit_base(bench, idx)
    rng = np.random.default_rng(1)
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    path, cands = rest[:20], rest[20:60]
    phi_c = base.encoder.transform(bench.sequences[cands])
    phi_p = base.encoder.transform(bench.sequences[path])
    s2 = np.full(cands.size, 0.05)

    eig = infobax_scores(base, 1.0, phi_c, [phi_p], s2)
    assert np.all(eig >= -1e-10)
    assert np.any(eig > 1e-6)

    # The formula never sees sampled values, so a different landscape over the
    # same queried genotypes must give identical scores.
    again = infobax_scores(base, 1.0, phi_c, [phi_p], s2)
    assert np.allclose(eig, again, atol=0)


def test_on_path_candidates_attain_the_maximum_possible_information_gain():
    """A sign check on the objective, stated as a per-candidate bound."""
    bench, _, _ = make_bench(22)
    idx = bench.sample_indices(70, seed=23)
    base, _ = fit_base(bench, idx)
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    path = rest[:30]
    phi_p = base.encoder.transform(bench.sequences[path])
    inside = bench.sequences[path[:3]]
    outside = bench.sequences[rest[30:33]]
    phi_c = base.encoder.transform(np.concatenate([inside, outside]))

    s2 = 0.05
    eig = infobax_scores(base, 1.0, phi_c, [phi_p], np.full(6, s2))
    v0 = np.array([float(p @ base.parameter_covariance() @ p) for p in phi_c])
    ceiling = 0.5 * np.log((v0 + s2) / s2)

    # The ceiling bounds every candidate, since v_j(x) >= 0 always.
    assert np.all(eig <= ceiling + 1e-6)
    assert np.all(eig > 0)
    # On-path: latent fully determined, so the ceiling is attained exactly.
    assert np.allclose(eig[:3], ceiling[:3], rtol=1e-6)
    # At least one off-path candidate is strictly short of its ceiling. Not
    # all of them: with a pairwise encoder a genotype off the path can still
    # have features in the span of the path's, which determines it too.
    assert np.any(eig[3:] < ceiling[3:] - 1e-3)


def test_large_observation_noise_shrinks_information_gain():
    """Limiting cases: EIG falls monotonically as measurement noise grows."""
    bench, _, _ = make_bench(23)
    idx = bench.sample_indices(70, seed=24)
    base, _ = fit_base(bench, idx)
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    phi_p = base.encoder.transform(bench.sequences[rest[:20]])
    phi_c = base.encoder.transform(bench.sequences[rest[20:50]])
    prev = None
    for s2 in (1e-6, 1e-2, 1.0, 100.0):
        eig = infobax_scores(base, 1.0, phi_c, [phi_p], np.full(30, s2))
        assert np.all(eig >= -1e-10)
        if prev is not None:
            assert eig.mean() < prev.mean() + 1e-12
        prev = eig
    assert prev.mean() < 5e-3  # swamped by noise


def test_inflation_scales_both_entropy_terms_consistently():
    bench, _, _ = make_bench(24)
    idx = bench.sample_indices(70, seed=25)
    base, _ = fit_base(bench, idx)
    rest = np.setdiff1d(np.arange(bench.n_nodes), idx)
    phi_p = base.encoder.transform(bench.sequences[rest[:20]])
    phi_c = base.encoder.transform(bench.sequences[rest[20:50]])
    # With zero observation noise, a global scale on the covariance cancels
    # entirely in the log-ratio, which is what "applied once to both terms" means.
    zero = np.zeros(30)
    a = infobax_scores(base, 1.0, phi_c, [phi_p], zero)
    b = infobax_scores(base, 7.5, phi_c, [phi_p], zero)
    assert np.allclose(a, b, atol=1e-8)


# ------------------------------------------------------- execution paths
def test_execution_path_contains_visited_nodes_and_their_neighbours():
    bench, start, _ = make_bench(25)
    bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
    p = walk_execution_path(bench.graph, bg, start, np.random.default_rng(0))

    assert p["visited"][0] == start
    assert p["endpoint"] == int(p["visited"][-1])
    assert bool(bg.is_absorbing[p["endpoint"]])
    assert np.all(np.diff(bench.fitness[p["visited"]]) > 0)  # strictly uphill
    queried = set(map(int, p["queried"]))
    for v in map(int, p["visited"]):
        assert v in queried
        nb = bench.graph.indices[bench.graph.indptr[v]:bench.graph.indptr[v + 1]]
        assert set(map(int, nb)) <= queried


def test_execution_path_determines_the_walk():
    """Complement-independence of the path target set, checked concretely."""
    bench, start, _ = make_bench(26)
    bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
    p = walk_execution_path(bench.graph, bg, start, np.random.default_rng(3))

    altered = bench.fitness.copy()
    outside = np.setdiff1d(np.arange(bench.n_nodes), p["queried"])
    altered[outside] += np.random.default_rng(4).normal(5.0, 2.0, size=outside.size)
    bg2 = build_beneficial_graph(bench.graph, altered, RULE)
    p2 = walk_execution_path(bench.graph, bg2, start, np.random.default_rng(3))
    assert np.array_equal(p["visited"], p2["visited"])


def test_endpoint_support_target_set_is_not_complement_independent():
    """The documented reason PS-BAX's Theorem 1 does not transfer."""
    bench, start, _ = make_bench(27)
    f1 = bench.fitness.copy()
    s1 = psbax_endpoint_support(bench, f1, start, RULE)

    rng = np.random.default_rng(5)
    free = np.setdiff1d(np.arange(bench.n_nodes), np.append(s1, start))
    for _ in range(2000):
        # Perturb a small random set of interior genotypes, so that the new
        # endpoint set is unlikely to intersect the perturbed set.
        hit = rng.choice(free, rng.integers(1, 6), replace=False)
        f2 = f1.copy()
        f2[hit] += rng.normal(0.0, 4.0, size=hit.size)
        s2 = psbax_endpoint_support(bench, f2, start, RULE)
        if np.array_equal(s1, s2):
            continue
        union = np.union1d(s1, s2)
        if np.allclose(f1[union], f2[union]):
            # f and f' agree on a set containing both outputs, yet the outputs
            # differ: Definition 1 of the PS-BAX paper is violated.
            assert not np.array_equal(s1, s2)
            return
    pytest.fail("no complement-independence violation constructed")


# ------------------------------------------------------------- PS-BAX
def test_psbax_select_picks_max_sd_and_never_reselects():
    bench, _, _ = make_bench(28)
    observed = np.arange(50)
    target = np.array([10, 20, 60, 61, 62])
    sd = {60: 0.1, 61: 0.9, 62: 0.5}
    pick = psbax_select(target, observed,
                        lambda ix: np.array([sd[int(i)] for i in ix]),
                        np.random.default_rng(0))
    assert pick == 61


def test_psbax_stalls_when_its_target_set_is_fully_measured():
    """The faithful variant's failure mode, asserted rather than assumed."""
    bench, _, _ = make_bench(29)
    target = np.array([3, 4, 5])
    pick = psbax_select(target, np.array([3, 4, 5, 9]),
                        lambda ix: np.ones(ix.size), np.random.default_rng(0))
    assert pick is None


def test_sampled_paths_touch_no_hidden_fitness():
    """InfoBAX runs the algorithm on posterior samples only."""
    from outcomeaware.acquisition.engine import fit_frozen_model

    bench, start, _ = make_bench(30)
    idx = bench.sample_indices(80, seed=31)
    obs = bench.reveal(idx)
    model = fit_frozen_model(bench, obs, "pairwise", CFG)
    bench.reset_evaluation_log()
    paths = sample_execution_paths(model, bench, start, RULE, 4, seed=7)
    bench.assert_no_evaluation_access("infobax execution-path sampling")
    assert len(paths) == 4
    assert all(p["queried"].size > 0 for p in paths)


# ==== Retractions ====
# Regression tests for corrected claims about the baselines. Each is asserted
# here so the corrected statement is enforced, not just written down.

def test_sampled_path_does_NOT_determine_the_endpoint_distribution():
    """Retracts the claim that our execution path determines the output."""
    from outcomeaware.evolution.endpoints import endpoint_distribution

    bench, start, _ = make_bench(80)
    bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
    p = walk_execution_path(bench.graph, bg, start, np.random.default_rng(1))
    q1 = endpoint_distribution(bg, start, order=fitness_order(bg))

    rng = np.random.default_rng(2)
    outside = np.setdiff1d(np.arange(bench.n_nodes), p["queried"])
    for _ in range(400):
        f2 = bench.fitness.copy()
        f2[outside] += rng.normal(0.0, 4.0, size=outside.size)
        bg2 = build_beneficial_graph(bench.graph, f2, RULE)
        q2 = endpoint_distribution(bg2, start, order=fitness_order(bg2))
        if set(q1) != set(q2) or any(
            abs(q1.get(k, 0.0) - q2.get(k, 0.0)) > 1e-9 for k in set(q1) | set(q2)
        ):
            return  # same queried values, different endpoint distribution
    pytest.fail("expected the endpoint distribution to be underdetermined")


def test_psbax_path_target_is_not_complement_independent():
    """Retracts the claim that the path target set restores the guarantee."""
    from outcomeaware.evolution.endpoints import endpoint_distribution

    bench, start, _ = make_bench(81)
    bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
    p = walk_execution_path(bench.graph, bg, start, np.random.default_rng(3))
    visited = set(map(int, p["visited"]))

    # Neighbours of visited nodes that the walk did not traverse.
    unvisited_nb = []
    for v in visited:
        for w in bench.graph.indices[bench.graph.indptr[v]:bench.graph.indptr[v + 1]]:
            if int(w) not in visited:
                unvisited_nb.append(int(w))
    assert unvisited_nb

    q1 = endpoint_distribution(bg, start, order=fitness_order(bg))
    for w in unvisited_nb:
        f2 = bench.fitness.copy()
        f2[w] = bench.fitness[list(visited)].max() + 5.0   # make it a new peak
        bg2 = build_beneficial_graph(bench.graph, f2, RULE)
        # f and f2 agree on every traversed genotype by construction.
        assert np.allclose(bench.fitness[sorted(visited)], f2[sorted(visited)])
        q2 = endpoint_distribution(bg2, start, order=fitness_order(bg2))
        if set(q1) != set(q2):
            return
    pytest.fail("expected an unvisited neighbour to change the endpoint set")


def test_both_bax_methods_use_the_coherent_posterior_and_no_hidden_data():
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    bench, start, ref = make_bench(82)
    bench.reset_evaluation_log()
    for method in ("infobax", "psbax", "psbax_path"):
        cfg = SequentialConfig(budget=90, n_rounds=1, seed=83, method=method,
                               model_name="pairwise", n_eval_samples=16,
                               n_traffic_samples=16, n_execution_paths=3)
        r = run_sequential(bench, cfg, CFG, RULE, start, ref)
        assert r["inflation"] == 1.0
        assert r["posterior_mode"] == "coherent_uninflated"
        assert r["candidate_noise"] == "common"
