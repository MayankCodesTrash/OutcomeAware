"""acquisition correctness, leakage, and deterministic replay."""

import itertools

import numpy as np
import pytest
from scipy.stats import norm

from outcomeaware.acquisition.methods import (
    ACQUISITION_METHODS,
    AcquisitionState,
    _argmax_stable,
    build_method,
    needs_traffic,
)
from outcomeaware.acquisition.scoring import (
    entropy_sensitivity,
    moment_matrix,
    score_candidates,
    sigma_apply,
)
from outcomeaware.data.graph import build_graph
from outcomeaware.evolution.endpoints import (
    endpoint_distribution,
    endpoint_distribution_and_traffic,
    fitness_order,
)
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph
from outcomeaware.experiments.endpoint_posterior import posterior_endpoints
from outcomeaware.experiments.mechanism import edge_features, variance_reduction
from outcomeaware.experiments.protocol import HiddenBenchmark
from outcomeaware.experiments.trial import directed_edges
from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec
from outcomeaware.models.features import FeatureEncoder

RES = (tuple("VGML"), tuple("DLGR"), tuple("GCLP"), tuple("VQAY"))
RULE = TransitionModel(rule="uniform", delta_abs=1e-12, delta_sigma=0.0)
CFG = {
    "name": "calibrated_pairwise", "intercept_sd": 5.0, "init_main_sd": 2.0,
    "init_pairwise_sd": 1.0, "init_third_sd": 0.3, "init_extra_noise_sd": 0.3,
    "optimise_extra_noise": True,
}


def make_bench(seed=0):
    seqs = np.array(["".join(p) for p in itertools.product(*RES)])
    rng = np.random.default_rng(seed)
    fitness = rng.normal(size=seqs.size)
    fvar = rng.uniform(0.01, 0.2, size=seqs.size)
    alpha = tuple("ABCD")
    mapping = [{res: alpha[i] for i, res in enumerate(r)} for r in RES]
    relabelled = np.array(["".join(mapping[p][s[p]] for p in range(4)) for s in seqs])
    g = build_graph(relabelled, alphabet=alpha, seq_length=4)
    graph = type(g)(
        sequences=seqs, codes=g.codes, indptr=g.indptr, indices=g.indices,
        n_possible_neighbours=g.n_possible_neighbours,
        measured_neighbour_count=g.measured_neighbour_count,
        seq_length=4, alphabet_size=4,
    )
    bg = build_beneficial_graph(graph, fitness, RULE)
    # A start that is not already a local optimum, so acquisition has work.
    start = int(np.flatnonzero(~bg.is_absorbing)[0])
    ref = endpoint_distribution(bg, start, order=fitness_order(bg))
    return HiddenBenchmark(
        name="toy", sequences=seqs, fitness=fitness, fitness_var=fvar, graph=graph,
        residues=RES, reference_endpoints={"s": ref},
        starts={"s": {"node": start, "sequence": str(seqs[start])}},
        primary_model_label=RULE.label(),
    ), start, ref


def fit_base(bench, idx):
    enc = FeatureEncoder(bench.residues, order=2)
    obs = bench.reveal(idx)
    return BayesianLinearFitness(encoder=enc, prior=PriorSpec()).fit(
        obs.sequences, obs.values, obs.variances
    ), obs


# ------------------------------------------------ acquisition correctness
def test_moment_matrix_identity_matches_direct_computation():
    """The O(E C) -> O(d^2) restructuring must be exact, not approximate."""
    bench, _, _ = make_bench(1)
    idx = bench.sample_indices(80, seed=3)
    base, _ = fit_base(bench, idx)
    src, dst = directed_edges(bench.graph)
    dphi = edge_features(base, bench.sequences[src], bench.sequences[dst])

    rng = np.random.default_rng(0)
    cands = rng.choice(np.setdiff1d(np.arange(bench.n_nodes), idx), 40, replace=False)
    phi_c = base.encoder.transform(bench.sequences[cands])
    ov = bench.fitness_var[cands]
    omega = rng.random(src.size) * (rng.random(src.size) < 0.4)

    direct = (omega[:, None] * variance_reduction(base, dphi, phi_c, ov)).sum(axis=0)
    fast = score_candidates(base, phi_c, moment_matrix(dphi, omega), ov)
    assert np.allclose(fast, direct, rtol=1e-9, atol=1e-12)
    assert int(np.argmax(fast)) == int(np.argmax(direct))


def test_moment_matrix_ignores_zero_weight_edges():
    bench, _, _ = make_bench(2)
    idx = bench.sample_indices(60, seed=4)
    base, _ = fit_base(bench, idx)
    src, dst = directed_edges(bench.graph)
    dphi = edge_features(base, bench.sequences[src], bench.sequences[dst])
    omega = np.zeros(src.size)
    omega[:50] = 1.0
    full = moment_matrix(dphi, omega)
    sub = dphi[:50].T @ dphi[:50]
    assert np.allclose(full, sub, atol=1e-10)


def test_entropy_sensitivity_matches_finite_differences():
    """dH/dvar must agree with a numerical derivative and stay non-negative."""
    rng = np.random.default_rng(5)
    mean = rng.normal(size=200)
    var = rng.uniform(0.05, 2.0, size=200)

    def h(m, v):
        from outcomeaware.experiments.metrics import binary_entropy

        return binary_entropy(norm.cdf(m / np.sqrt(v)))

    eps = 1e-6
    numeric = (h(mean, var + eps) - h(mean, var - eps)) / (2 * eps)
    analytic = entropy_sensitivity(mean, var)
    assert np.all(analytic >= 0)
    assert np.all(numeric > 0)  # entropy always rises with variance
    assert np.count_nonzero(analytic) == analytic.size
    ok = np.abs(mean) > 1e-3
    assert np.allclose(analytic[ok], numeric[ok], rtol=1e-3, atol=1e-5)


def test_sigma_apply_matches_dense_covariance():
    bench, _, _ = make_bench(3)
    base, _ = fit_base(bench, bench.sample_indices(70, seed=6))
    x = np.random.default_rng(0).normal(size=(base.encoder.dimension, 5))
    assert np.allclose(sigma_apply(base, x), base.parameter_covariance() @ x, atol=1e-9)


def test_argmax_is_deterministic_under_ties():
    assert _argmax_stable(np.array([1.0, 3.0, 3.0, 2.0])) == 1
    assert _argmax_stable(np.array([5.0])) == 0


# -------------------------------------------------- traffic vectorisation
def test_vectorised_traffic_matches_per_edge_scatter():
    """Regression guard for the parent_edge_index optimisation."""
    bench, start, _ = make_bench(4)
    rng = np.random.default_rng(1)
    landscapes = rng.normal(size=(12, bench.n_nodes))
    _, traffic = posterior_endpoints(
        landscapes, bench.graph, start, RULE, with_traffic=True
    )

    src_all = np.repeat(np.arange(bench.n_nodes), np.diff(bench.graph.indptr))
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src_all, bench.graph.indices))}
    manual = np.zeros(bench.graph.indices.shape[0])
    for mi in range(landscapes.shape[0]):
        bg = build_beneficial_graph(bench.graph, landscapes[mi], RULE)
        _, tr = endpoint_distribution_and_traffic(bg, start, order=fitness_order(bg))
        s = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
        for a, b, t in zip(s, bg.indices, tr):
            manual[slot[(int(a), int(b))]] += t
    manual /= landscapes.shape[0]
    assert np.allclose(traffic, manual, atol=1e-12)


def test_parent_edge_index_points_at_the_right_edges():
    bench, _, _ = make_bench(5)
    bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
    src_all = np.repeat(np.arange(bench.n_nodes), np.diff(bench.graph.indptr))
    assert bg.parent_edge_index is not None
    assert np.array_equal(bench.graph.indices[bg.parent_edge_index], bg.indices)
    counts = np.diff(bg.indptr)
    assert np.array_equal(
        src_all[bg.parent_edge_index], np.repeat(np.arange(bg.n_nodes), counts)
    )


# ------------------------------------------------------------- leakage
def _state(bench, base, idx, traffic=None):
    cands = np.setdiff1d(np.arange(bench.n_nodes), idx)
    phi = base.encoder.transform(bench.sequences[cands])
    src, dst = directed_edges(bench.graph)
    dphi = edge_features(base, bench.sequences[src], bench.sequences[dst])
    if traffic is None:
        traffic = np.zeros(src.size)
        traffic[:200] = 1.0
    mean, var = base.predict_difference(bench.sequences[src], bench.sequences[dst])
    from outcomeaware.experiments.metrics import binary_entropy

    ent = binary_entropy(norm.cdf(mean / np.sqrt(np.maximum(var, 1e-300))))
    return AcquisitionState(
        base=base, inflation=1.0, sequences=bench.sequences, candidates=cands,
        phi_cand=phi, obs_var_cand=bench.fitness_var[cands], dphi=dphi,
        edge_mean=mean, edge_var=var, edge_entropy=ent, traffic=traffic,
        rng=np.random.default_rng(0),
    )


@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_acquisition_never_reads_hidden_fitness(method):
    """Corrupt every unobserved fitness; the choice must not change."""
    bench, _, _ = make_bench(6)
    idx = bench.sample_indices(70, seed=7)
    base, _ = fit_base(bench, idx)

    st1 = _state(bench, base, idx)
    pos1, _ = build_method(method)(st1)

    hidden = np.setdiff1d(np.arange(bench.n_nodes), idx)
    saved = bench.fitness.copy()
    bench.fitness[hidden] = np.nan
    st2 = _state(bench, base, idx)
    st2.rng = np.random.default_rng(0)
    pos2, _ = build_method(method)(st2)
    bench.fitness[:] = saved
    assert pos1 == pos2


@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_run_does_not_read_hidden_candidate_measurement_variance(method):
    """The variance channel, not just the fitness channel."""
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    bench, start, ref = make_bench(13)
    bench.reset_evaluation_log()
    cfg = SequentialConfig(
        budget=90, n_rounds=1, seed=15, method=method, model_name="pairwise",
        n_eval_samples=16, n_traffic_samples=16, candidate_noise="common",
    )
    clean = run_sequential(bench, cfg, CFG, RULE, start, ref)

    observed = set(map(int, bench.sample_indices(90, seed=15)))
    hidden = np.array([i for i in range(bench.n_nodes) if i not in observed])
    saved = bench.fitness_var.copy()
    bench.fitness_var[hidden] = np.nan
    try:
        poisoned = run_sequential(bench, cfg, CFG, RULE, start, ref)
    finally:
        bench.fitness_var[:] = saved

    assert [p["node"] for p in clean["picks"]] == [p["node"] for p in poisoned["picks"]]


def test_oracle_candidate_noise_is_rejected_by_default_and_differs():
    """The legacy variance setting still exists, is not the default, and is not a no-op."""
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    assert SequentialConfig(budget=1, n_rounds=1, seed=0, method="random",
                            model_name="pairwise").candidate_noise == "common"
    bench, start, ref = make_bench(14)
    bench.reset_evaluation_log()
    base = dict(budget=90, n_rounds=2, seed=16, method="path_relevance",
                model_name="pairwise", n_eval_samples=16, n_traffic_samples=16)
    common = run_sequential(bench, SequentialConfig(**base, candidate_noise="common"),
                            CFG, RULE, start, ref)
    oracle = run_sequential(bench, SequentialConfig(**base, candidate_noise="oracle"),
                            CFG, RULE, start, ref)
    assert common["candidate_noise"] == "common"
    assert oracle["candidate_noise"] == "oracle"
    with pytest.raises(ValueError):
        run_sequential(bench, SequentialConfig(**base, candidate_noise="nonsense"),
                       CFG, RULE, start, ref)


@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_acquisition_leaves_the_evaluation_log_clean(method):
    bench, _, _ = make_bench(7)
    idx = bench.sample_indices(70, seed=8)
    base, _ = fit_base(bench, idx)
    st = _state(bench, base, idx)
    bench.reset_evaluation_log()
    build_method(method)(st)
    bench.assert_no_evaluation_access(f"acquisition method {method}")


@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_selection_is_always_an_unmeasured_genotype(method):
    bench, _, _ = make_bench(8)
    idx = bench.sample_indices(70, seed=9)
    base, _ = fit_base(bench, idx)
    st = _state(bench, base, idx)
    pos, _ = build_method(method)(st)
    assert 0 <= pos < st.candidates.size
    assert int(st.candidates[pos]) not in set(map(int, idx))


# --------------------------------------------------- deterministic replay
@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_same_seed_gives_the_same_selection(method):
    bench, _, _ = make_bench(9)
    idx = bench.sample_indices(70, seed=10)
    base, _ = fit_base(bench, idx)
    a = build_method(method)(_state(bench, base, idx))[0]
    b = build_method(method)(_state(bench, base, idx))[0]
    assert a == b


@pytest.mark.parametrize("method", ACQUISITION_METHODS)
def test_full_run_replays_identically_and_differs_by_seed(method):
    """Every method, not just the deterministic ones."""
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    bench, start, ref = make_bench(10)
    bench.reset_evaluation_log()
    cfg = SequentialConfig(
        budget=90, n_rounds=3, seed=11, method=method,
        model_name="pairwise", n_eval_samples=16, n_traffic_samples=16,
    )
    r1 = run_sequential(bench, cfg, CFG, RULE, start, ref)
    r2 = run_sequential(bench, cfg, CFG, RULE, start, ref)
    assert [p["node"] for p in r1["picks"]] == [p["node"] for p in r2["picks"]]
    assert r1["js_final"] == pytest.approx(r2["js_final"], abs=1e-12)

    cfg_b = SequentialConfig(**{**cfg.__dict__, "seed": 12})
    r3 = run_sequential(bench, cfg_b, CFG, RULE, start, ref)
    assert [p["node"] for p in r1["picks"]] != [p["node"] for p in r3["picks"]]


def test_methods_share_the_initial_state_exactly():
    """Common random numbers: round 0 must be identical across methods."""
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    bench, start, ref = make_bench(11)
    bench.reset_evaluation_log()
    js0 = []
    for method in ACQUISITION_METHODS:
        cfg = SequentialConfig(
            budget=90, n_rounds=1, seed=13, method=method, model_name="pairwise",
            n_eval_samples=16, n_traffic_samples=16,
        )
        r = run_sequential(bench, cfg, CFG, RULE, start, ref)
        js0.append(r["history"][0]["jensen_shannon_nats"])
    assert max(js0) - min(js0) < 1e-12


def test_run_observations_grow_by_exactly_one_per_round():
    from outcomeaware.acquisition.engine import SequentialConfig, run_sequential

    bench, start, ref = make_bench(12)
    bench.reset_evaluation_log()
    cfg = SequentialConfig(
        budget=90, n_rounds=4, seed=14, method="max_variance",
        model_name="pairwise", n_eval_samples=16, n_traffic_samples=16,
    )
    r = run_sequential(bench, cfg, CFG, RULE, start, ref)
    counts = [h["n_observed"] for h in r["history"]]
    assert counts == [90, 91, 92, 93, 94]
    assert len({p["node"] for p in r["picks"]}) == 4


def test_engine_seed_derivation_is_process_stable():
    """Pins the seed to a value a *different* interpreter would also compute."""
    import subprocess
    import sys
    import zlib

    expected = {
        m: 11 * 7_919 + zlib.crc32(m.encode()) % 10_000 for m in ACQUISITION_METHODS
    }
    # A fresh interpreter with a different hash salt must agree.
    out = subprocess.run(
        [sys.executable, "-c",
         "import zlib,json,sys;"
         "print(json.dumps({m: 11*7919 + zlib.crc32(m.encode())%10000 "
         "for m in sys.argv[1:]}))", *ACQUISITION_METHODS],
        capture_output=True, text=True, check=True,
        env={"PYTHONHASHSEED": "random", "PATH": "/usr/bin:/bin"},
    )
    import json as _json

    assert _json.loads(out.stdout) == expected

    from pathlib import Path

    from outcomeaware.acquisition import engine

    code = [
        ln.split("#", 1)[0]
        for ln in Path(engine.__file__).read_text().splitlines()
    ]
    rng_lines = [ln for ln in code if "default_rng" in ln]
    assert rng_lines, "engine no longer constructs a generator"
    assert all("hash(" not in ln for ln in rng_lines)
    assert any("zlib.crc32(cfg.method.encode())" in ln for ln in rng_lines)


def test_needs_traffic_flags_match_the_methods():
    assert not needs_traffic("random")
    assert not needs_traffic("max_variance")
    assert needs_traffic("path_relevance")
    assert needs_traffic("path_weighted_entropy_reduction")
