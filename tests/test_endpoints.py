"""Endpoint-distribution tests, including the hand-computable cases."""

import itertools

import numpy as np
import pytest

from outcomeaware.data.graph import build_graph
from outcomeaware.evolution.endpoints import (
    endpoint_distribution,
    entropy,
    fitness_order,
    jensen_shannon,
    shared_support,
    as_dense,
    total_variation,
)
from outcomeaware.evolution.simulation import (
    compare_exact_mc,
    default_tolerance,
    mc_endpoint_distribution,
)
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph

TINY = tuple("ACD")
BIN = tuple("AC")


def make(seqs, fitness, alphabet=TINY, length=3, model=None):
    g = build_graph(np.array(seqs), alphabet=alphabet, seq_length=length)
    idx = {s: g.index_of(s) for s in seqs}
    f = np.array([fitness[s] for s in g.sequences])
    bg = build_beneficial_graph(g, f, model or TransitionModel(rule="uniform"))
    return g, bg, idx


# --- Test 1: single ascending path -----------------------------------------
def test_single_ascending_path():
    seqs = ["AAA", "CAA", "DAA"]  # all differ at position 0 -> a triangle
    # Make a genuine path by using position 0 and 1 instead:
    seqs = ["AAA", "CAA", "CCA"]
    g, bg, idx = make(seqs, {"AAA": 0.0, "CAA": 1.0, "CCA": 2.0})
    q = endpoint_distribution(bg, idx["AAA"])
    assert q == {idx["CCA"]: pytest.approx(1.0)}


# --- Test 2: two competing peaks, exact 1/3 : 2/3 --------------------------
def test_two_competing_peaks_power_beta_one():
    # AAA neighbours CAA (+1) and DAA (+2); both are absorbing because the
    # only other node they could reach is each other and AAA is below them.
    seqs = ["AAA", "CAA", "DAA"]
    g, bg, idx = make(
        seqs,
        {"AAA": 0.0, "CAA": 1.0, "DAA": 2.0},
        model=TransitionModel(rule="power", beta=1.0),
    )
    # CAA -> DAA is also beneficial (they are neighbours), so peaks are not
    # independent; use a geometry where the two peaks are NOT adjacent.
    seqs = ["AAA", "CAA", "ACA"]
    g, bg, idx = make(
        seqs,
        {"AAA": 0.0, "CAA": 1.0, "ACA": 2.0},
        model=TransitionModel(rule="power", beta=1.0),
    )
    assert bg.is_absorbing[idx["CAA"]] and bg.is_absorbing[idx["ACA"]]
    q = endpoint_distribution(bg, idx["AAA"])
    assert q[idx["CAA"]] == pytest.approx(1 / 3)
    assert q[idx["ACA"]] == pytest.approx(2 / 3)


def test_two_competing_peaks_uniform_is_one_half():
    """The same landscape under the uniform rule: magnitudes must not matter."""
    seqs = ["AAA", "CAA", "ACA"]
    g, bg, idx = make(
        seqs,
        {"AAA": 0.0, "CAA": 1.0, "ACA": 2.0},
        model=TransitionModel(rule="uniform"),
    )
    q = endpoint_distribution(bg, idx["AAA"])
    assert q[idx["CAA"]] == pytest.approx(0.5)
    assert q[idx["ACA"]] == pytest.approx(0.5)


# --- Test 3: multiple paths converging on one endpoint ---------------------
def test_multiple_paths_to_one_endpoint_sum_correctly():
    # AAA -> {CAA, ACA} -> CCA. Both intermediates lead only to CCA.
    seqs = ["AAA", "CAA", "ACA", "CCA"]
    g, bg, idx = make(
        seqs, {"AAA": 0.0, "CAA": 1.0, "ACA": 1.0, "CCA": 5.0}
    )
    q = endpoint_distribution(bg, idx["AAA"])
    assert q == {idx["CCA"]: pytest.approx(1.0)}
    # And the mass really did split and rejoin:
    nbr, p = bg.out_neighbours(idx["AAA"])
    assert len(nbr) == 2 and p == pytest.approx([0.5, 0.5])


# --- Test 4: already at a local optimum ------------------------------------
def test_start_at_local_optimum():
    seqs = ["AAA", "CAA", "ACA"]
    g, bg, idx = make(seqs, {"AAA": 9.0, "CAA": 1.0, "ACA": 2.0})
    q = endpoint_distribution(bg, idx["AAA"])
    assert q == {idx["AAA"]: pytest.approx(1.0)}


# --- Test 5: fitness ties --------------------------------------------------
def test_fitness_ties_block_transitions_and_create_absorption():
    """Documented rule: a tie is not a beneficial step, so a tied pair at the
    top of a landscape is absorbing and the walk stops at whichever it reached."""
    seqs = ["AAA", "CAA", "ACA"]
    g, bg, idx = make(seqs, {"AAA": 0.0, "CAA": 1.0, "ACA": 1.0})
    assert bg.is_absorbing[idx["CAA"]] and bg.is_absorbing[idx["ACA"]]
    q = endpoint_distribution(bg, idx["AAA"])
    assert q[idx["CAA"]] == pytest.approx(0.5)
    assert q[idx["ACA"]] == pytest.approx(0.5)

    # A tie at the start does not trap the walk if something strictly better exists.
    g2, bg2, idx2 = make(seqs, {"AAA": 1.0, "CAA": 1.0, "ACA": 2.0})
    q2 = endpoint_distribution(bg2, idx2["AAA"])
    assert q2 == {idx2["ACA"]: pytest.approx(1.0)}


# --- Test 6: probability conservation on random landscapes -----------------
@pytest.mark.parametrize("rule,beta", [("uniform", None), ("power", 1.0), ("power", 2.5)])
def test_probability_conservation_random(rule, beta):
    rng = np.random.default_rng(11)
    seqs = np.array(["".join(p) for p in itertools.product(TINY, repeat=3)])
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    model = (
        TransitionModel(rule="uniform")
        if rule == "uniform"
        else TransitionModel(rule="power", beta=beta)
    )
    for _ in range(25):
        f = rng.normal(size=g.n_nodes)
        bg = build_beneficial_graph(g, f, model)
        order = fitness_order(bg)
        for s in range(g.n_nodes):
            q = endpoint_distribution(bg, s, order=order)
            assert sum(q.values()) == pytest.approx(1.0, abs=1e-12)
            assert all(v >= 0 for v in q.values())
            assert all(bg.is_absorbing[k] for k in q)


# --- DP invariant ----------------------------------------------------------
def test_dp_order_invariant_every_predecessor_comes_first():
    """The DP is correct only if no unprocessed node can still push mass into
    the node being processed. Verify directly on random landscapes."""
    rng = np.random.default_rng(5)
    seqs = np.array(["".join(p) for p in itertools.product(TINY, repeat=3)])
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    for _ in range(20):
        f = rng.normal(size=g.n_nodes)
        bg = build_beneficial_graph(g, f, TransitionModel(rule="power", beta=1.0))
        order = fitness_order(bg)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        counts = np.diff(bg.indptr)
        src = np.repeat(np.arange(bg.n_nodes), counts)
        assert np.all(rank[src] < rank[bg.indices])


def test_pruning_does_not_change_the_answer():
    rng = np.random.default_rng(7)
    seqs = np.array(["".join(p) for p in itertools.product(TINY, repeat=3)])
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    f = rng.normal(size=g.n_nodes)
    bg = build_beneficial_graph(g, f, TransitionModel(rule="power", beta=1.0))
    for s in range(g.n_nodes):
        a = endpoint_distribution(bg, s, prune=True)
        b = endpoint_distribution(bg, s, prune=False)
        assert a.keys() == b.keys()
        for k in a:
            assert a[k] == pytest.approx(b[k], abs=1e-15)


# --- Exact vs Monte Carlo --------------------------------------------------
def test_exact_matches_monte_carlo_binary_landscape():
    rng = np.random.default_rng(13)
    seqs = np.array(["".join(p) for p in itertools.product(BIN, repeat=5)])
    g = build_graph(seqs, alphabet=BIN, seq_length=5)
    f = rng.normal(size=g.n_nodes)
    bg = build_beneficial_graph(g, f, TransitionModel(rule="power", beta=1.0))

    start = g.index_of("AAAAA")
    exact = endpoint_distribution(bg, start)
    n_walks = 40_000
    mc = mc_endpoint_distribution(bg, start, n_walks, seed=1)
    cmp = compare_exact_mc(exact, mc)
    assert cmp["max_abs_discrepancy"] < default_tolerance(n_walks)


# --- Metrics ---------------------------------------------------------------
def test_metric_edge_cases():
    p = np.array([1.0, 0.0])
    q = np.array([0.0, 1.0])
    assert jensen_shannon(p, p) == pytest.approx(0.0)
    assert jensen_shannon(p, q) == pytest.approx(np.log(2))
    assert total_variation(p, q) == pytest.approx(1.0)
    assert entropy({0: 0.5, 1: 0.5}) == pytest.approx(np.log(2))
    assert entropy({0: 1.0}) == pytest.approx(0.0)


def test_shared_support_alignment():
    d1 = {3: 0.5, 7: 0.5}
    d2 = {7: 1.0}
    sup = shared_support([d1, d2])
    v1, v2 = as_dense(d1, sup), as_dense(d2, sup)
    assert v1.sum() == pytest.approx(1.0)
    assert v2.sum() == pytest.approx(1.0)
    assert v1.shape == v2.shape == (2,)
