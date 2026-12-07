"""observation protocol, leakage safeguards, endpoint aggregation."""

import itertools

import numpy as np
import pytest

from outcomeaware.data.graph import build_graph
from outcomeaware.evolution.endpoints import (
    endpoint_distribution,
    endpoint_distribution_and_traffic,
    fitness_order,
    node_visit_probabilities,
)
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph
from outcomeaware.experiments.endpoint_posterior import (
    EndpointPosterior,
    endpoint_metrics,
    posterior_endpoints,
    union_support,
)
from outcomeaware.experiments.protocol import HiddenBenchmark
from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec
from outcomeaware.models.features import FeatureEncoder

RES = (tuple("VGML"), tuple("DLGR"), tuple("GCLP"), tuple("VQAY"))
RULE = TransitionModel(rule="power", beta=1.0, delta_abs=1e-12, delta_sigma=0.0)


def make_bench(seed=0):
    seqs = np.array(["".join(p) for p in itertools.product(*RES)])
    rng = np.random.default_rng(seed)
    fitness = rng.normal(size=seqs.size)
    fvar = rng.uniform(0.01, 0.2, size=seqs.size)
    # Relabel onto a dense alphabet so the generic graph builder applies.
    alpha = tuple("ABCD")
    mapping = [{res: alpha[i] for i, res in enumerate(r)} for r in RES]
    relabelled = np.array(
        ["".join(mapping[p][s[p]] for p in range(4)) for s in seqs]
    )
    g = build_graph(relabelled, alphabet=alpha, seq_length=4)
    graph = type(g)(
        sequences=seqs, codes=g.codes, indptr=g.indptr, indices=g.indices,
        n_possible_neighbours=g.n_possible_neighbours,
        measured_neighbour_count=g.measured_neighbour_count,
        seq_length=4, alphabet_size=4,
    )
    bg = build_beneficial_graph(graph, fitness, RULE)
    ref = endpoint_distribution(bg, 0, order=fitness_order(bg))
    return HiddenBenchmark(
        name="toy", sequences=seqs, fitness=fitness, fitness_var=fvar, graph=graph,
        residues=RES, reference_endpoints={"start": ref},
        starts={"start": {"node": 0, "sequence": str(seqs[0])}},
        primary_model_label=RULE.label(),
    )


# ---------------------------------------------------------------- protocol
def test_reveal_returns_only_requested_genotypes():
    b = make_bench()
    idx = b.sample_indices(20, seed=1)
    obs = b.reveal(idx)
    assert len(obs) == 20
    assert np.array_equal(obs.indices, idx)
    assert np.array_equal(obs.sequences, b.sequences[idx])
    assert np.array_equal(obs.values, b.fitness[idx])


def test_sample_indices_are_unique_and_reproducible():
    b = make_bench()
    a1 = b.sample_indices(50, seed=3)
    a2 = b.sample_indices(50, seed=3)
    a3 = b.sample_indices(50, seed=4)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, a3)
    assert np.unique(a1).size == 50


def test_forced_inclusion_counts_against_budget():
    b = make_bench()
    idx = b.sample_indices(10, seed=5, include=(0, 7))
    assert idx.size == 10
    assert 0 in idx and 7 in idx


def test_resampled_mode_adds_noise_deposited_does_not():
    b = make_bench()
    idx = b.sample_indices(40, seed=6)
    dep = b.reveal(idx, noise_mode="deposited")
    res = b.reveal(idx, noise_mode="resampled", seed=6)
    assert np.array_equal(dep.values, b.fitness[idx])
    assert not np.allclose(res.values, b.fitness[idx])
    # Noise should be on the scale of the stated measurement sd.
    z = (res.values - b.fitness[idx]) / np.sqrt(b.fitness_var[idx])
    assert abs(float(np.mean(z))) < 0.6
    assert 0.4 < float(np.std(z)) < 2.0


def test_reveal_rejects_duplicates_and_out_of_range():
    b = make_bench()
    with pytest.raises(ValueError, match="duplicate"):
        b.reveal(np.array([1, 1, 2]))
    with pytest.raises(IndexError):
        b.reveal(np.array([10**6]))


# ------------------------------------------------------------- leakage guard
def test_fitting_never_touches_hidden_values():
    """The central safeguard: a fit must leave the evaluation log empty."""
    b = make_bench()
    obs = b.reveal(b.sample_indices(60, seed=7))
    b.reset_evaluation_log()
    enc = FeatureEncoder(RES, order=2)
    model = BayesianLinearFitness(encoder=enc)
    prior = model.fit_hyperparameters(obs.sequences, obs.values, obs.variances)
    model.fit(obs.sequences, obs.values, obs.variances, prior=prior)
    model.sample_joint(b.sequences, 8, seed=0)
    b.assert_no_evaluation_access("model fitting and sampling")


def test_evaluation_access_is_recorded_and_detected():
    b = make_bench()
    b.reset_evaluation_log()
    b.evaluation_view("a deliberate peek")
    assert b.evaluation_access_log() == ["a deliberate peek"]
    with pytest.raises(AssertionError, match="hidden benchmark values were accessed"):
        b.assert_no_evaluation_access("test section")


def test_predictions_are_identical_when_hidden_values_are_destroyed():
    """Strongest leakage test: corrupt every hidden value, refit, compare."""
    b = make_bench()
    idx = b.sample_indices(60, seed=8)
    obs = b.reveal(idx)
    enc = FeatureEncoder(RES, order=2)
    prior = PriorSpec()
    m1 = BayesianLinearFitness(encoder=enc, prior=prior).fit(
        obs.sequences, obs.values, obs.variances
    )
    pred1 = m1.predict_mean(b.sequences)

    hidden = np.setdiff1d(np.arange(b.n_nodes), idx)
    b.fitness[hidden] = np.nan
    b.fitness_var[hidden] = np.nan
    m2 = BayesianLinearFitness(encoder=enc, prior=prior).fit(
        obs.sequences, obs.values, obs.variances
    )
    assert np.allclose(pred1, m2.predict_mean(b.sequences), atol=0, rtol=0)


# ------------------------------------------------------------ edge traffic
def test_traffic_matches_endpoint_dp_and_conserves_flow():
    b = make_bench(seed=2)
    bg = build_beneficial_graph(b.graph, b.fitness, RULE)
    order = fitness_order(bg)
    q_plain = endpoint_distribution(bg, 0, order=order)
    q, traffic = endpoint_distribution_and_traffic(bg, 0, order=order)
    assert q.keys() == q_plain.keys()
    for k in q:
        assert q[k] == pytest.approx(q_plain[k], abs=1e-12)

    # Flow conservation: inflow + source = outflow + absorption, per node.
    counts = np.diff(bg.indptr)
    src = np.repeat(np.arange(bg.n_nodes), counts)
    outflow = np.zeros(bg.n_nodes)
    inflow = np.zeros(bg.n_nodes)
    np.add.at(outflow, src, traffic)
    np.add.at(inflow, bg.indices, traffic)
    absorbed = np.zeros(bg.n_nodes)
    for k, v in q.items():
        absorbed[k] = v
    source = np.zeros(bg.n_nodes)
    source[0] = 1.0
    assert np.allclose(inflow + source, outflow + absorbed, atol=1e-12)


def test_visit_probability_differs_from_endpoint_probability():
    b = make_bench(seed=3)
    bg = build_beneficial_graph(b.graph, b.fitness, RULE)
    order = fitness_order(bg)
    # Start from a genotype that is not already a local optimum, otherwise
    # visiting and halting coincide trivially.
    start = int(np.flatnonzero(~bg.is_absorbing)[0])
    visit = node_visit_probabilities(bg, start, order=order)
    q, _ = endpoint_distribution_and_traffic(bg, start, order=order)
    assert visit[start] == pytest.approx(1.0)
    for e, p in q.items():
        # A walk that halts at e must have visited e.
        assert visit[e] >= p - 1e-12
    assert np.any(visit > np.array([q.get(i, 0.0) for i in range(bg.n_nodes)]) + 1e-9)


# -------------------------------------------------- posterior endpoint support
def test_posterior_support_is_not_restricted_to_the_reference():
    """Forcing samples onto the reference support would leak the answer."""
    b = make_bench(seed=4)
    rng = np.random.default_rng(0)
    landscapes = rng.normal(size=(24, b.n_nodes))
    post, _ = posterior_endpoints(landscapes, b.graph, 0, RULE)
    ref = b.reference_endpoints["start"]
    assert set(post.mean) - set(ref), "posterior found no endpoint outside the reference"
    assert sum(post.mean.values()) == pytest.approx(1.0, abs=1e-9)


def test_each_posterior_sample_conserves_probability():
    b = make_bench(seed=5)
    rng = np.random.default_rng(1)
    landscapes = rng.normal(size=(16, b.n_nodes))
    post, _ = posterior_endpoints(landscapes, b.graph, 0, RULE)
    for d in post.per_sample:
        assert sum(d.values()) == pytest.approx(1.0, abs=1e-9)


def test_endpoints_align_by_genotype_identity_across_samples():
    b = make_bench(seed=6)
    rng = np.random.default_rng(2)
    landscapes = rng.normal(size=(12, b.n_nodes))
    post, _ = posterior_endpoints(landscapes, b.graph, 0, RULE)
    sup = union_support(post, b.reference_endpoints["start"])
    mat = post.sample_matrix(sup)
    assert mat.shape == (12, len(sup))
    # Column sums reproduce the posterior mean exactly, i.e. no misalignment.
    assert np.allclose(mat.mean(axis=0), post.as_dense(sup), atol=1e-12)
    assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-9)


def test_metrics_are_sane_on_identical_and_disjoint_distributions():
    ref = {3: 0.6, 7: 0.4}
    same = EndpointPosterior(mean=dict(ref), per_sample=[dict(ref)], n_samples=1)
    m = endpoint_metrics(same, ref)
    assert m["jensen_shannon_nats"] == pytest.approx(0.0, abs=1e-12)
    assert m["total_variation"] == pytest.approx(0.0, abs=1e-12)
    assert m["top_endpoint_correct"] is True

    other = {11: 1.0}
    disjoint = EndpointPosterior(mean=dict(other), per_sample=[dict(other)], n_samples=1)
    m2 = endpoint_metrics(disjoint, ref)
    assert m2["jensen_shannon_nats"] == pytest.approx(np.log(2), rel=1e-9)
    assert m2["total_variation"] == pytest.approx(1.0, abs=1e-12)
    assert m2["top_endpoint_correct"] is False


def test_posterior_endpoint_estimate_converges_with_sample_count():
    """More posterior samples must stabilise the aggregate, not wander."""
    b = make_bench(seed=7)
    enc = FeatureEncoder(RES, order=2)
    obs = b.reveal(b.sample_indices(80, seed=9))
    model = BayesianLinearFitness(encoder=enc).fit(
        obs.sequences, obs.values, obs.variances
    )
    big = model.sample_joint(b.sequences, 512, seed=3)
    full, _ = posterior_endpoints(big, b.graph, 0, RULE)

    from outcomeaware.evolution.endpoints import jensen_shannon

    drifts = []
    for m in (32, 128, 512):
        sub, _ = posterior_endpoints(big[:m], b.graph, 0, RULE)
        sup = union_support(sub, full.mean)
        drifts.append(jensen_shannon(sub.as_dense(sup), full.as_dense(sup)))
    assert drifts[-1] == pytest.approx(0.0, abs=1e-12)
    assert drifts[0] >= drifts[1] - 1e-9
