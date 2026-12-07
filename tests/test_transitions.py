"""Transition-model tests."""

import numpy as np
import pytest

from outcomeaware.data.graph import build_graph
from outcomeaware.evolution.transitions import (
    TransitionModel,
    build_beneficial_graph,
)

TINY = tuple("ACD")


def line_graph():
    """A -> B -> C path: AAA, CAA, DAA all differ at position 0."""
    seqs = np.array(["AAA", "CAA", "DAA"])
    return seqs, build_graph(seqs, alphabet=TINY, seq_length=3)


def test_beta_zero_is_rejected():
    """beta = 0 must be refused: 0.0 ** 0 == 1.0 would weight downhill moves."""
    assert 0.0**0 == 1.0, "premise of this guard"
    with pytest.raises(ValueError, match="beta must be strictly positive"):
        TransitionModel(rule="power", beta=0.0)


def test_uniform_rule_does_not_weight_deleterious_neighbours():
    seqs, g = line_graph()
    # CAA is the fittest; AAA mid; DAA lowest. From AAA only CAA is beneficial.
    f = np.array([1.0, 2.0, 0.0])
    bg = build_beneficial_graph(g, f, TransitionModel(rule="uniform"))
    i = g.index_of("AAA")
    nbr, p = bg.out_neighbours(i)
    assert list(seqs[nbr]) == ["CAA"]
    assert p == pytest.approx([1.0])
    # DAA is the global minimum and must not be absorbing-by-accident.
    assert not bg.is_absorbing[g.index_of("DAA")]
    assert bg.is_absorbing[g.index_of("CAA")]


def test_power_rule_weights_proportionally():
    seqs, g = line_graph()
    # From AAA: CAA is +1, DAA is +2.
    f = np.array([0.0, 1.0, 2.0])
    bg = build_beneficial_graph(g, f, TransitionModel(rule="power", beta=1.0))
    i = g.index_of("AAA")
    nbr, p = bg.out_neighbours(i)
    order = np.argsort(seqs[nbr])
    assert list(seqs[nbr][order]) == ["CAA", "DAA"]
    assert p[order] == pytest.approx([1 / 3, 2 / 3])


def test_power_rule_beta_two():
    seqs, g = line_graph()
    f = np.array([0.0, 1.0, 2.0])
    bg = build_beneficial_graph(g, f, TransitionModel(rule="power", beta=2.0))
    nbr, p = bg.out_neighbours(g.index_of("AAA"))
    order = np.argsort(seqs[nbr])
    assert p[order] == pytest.approx([1 / 5, 4 / 5])  # 1^2 : 2^2


def test_exact_ties_are_not_beneficial():
    seqs, g = line_graph()
    f = np.array([1.0, 1.0, 1.0])
    bg = build_beneficial_graph(g, f, TransitionModel(rule="uniform"))
    assert np.all(bg.is_absorbing)
    assert bg.n_beneficial_edges == 0


def test_noise_aware_threshold_suppresses_marginal_edges():
    seqs, g = line_graph()
    f = np.array([0.0, 0.1, 5.0])
    var = np.array([0.01, 0.01, 0.01])  # sd 0.1 each, pooled se ~0.141
    i = g.index_of("AAA")

    nominal = build_beneficial_graph(g, f, TransitionModel(rule="uniform"), fitness_var=var)
    assert set(seqs[nominal.out_neighbours(i)[0]]) == {"CAA", "DAA"}

    strict = build_beneficial_graph(
        g, f, TransitionModel(rule="uniform", delta_sigma=2.0), fitness_var=var
    )
    # +0.1 is below 2 * 0.141, so CAA drops out; +5.0 survives.
    assert list(seqs[strict.out_neighbours(i)[0]]) == ["DAA"]


def test_delta_sigma_requires_variance():
    seqs, g = line_graph()
    f = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="requires fitness_var"):
        build_beneficial_graph(g, f, TransitionModel(delta_sigma=1.0))


def test_negative_threshold_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        TransitionModel(delta_abs=-1e-6)


def test_invariants_hold_on_random_landscapes():
    import itertools

    rng = np.random.default_rng(3)
    seqs = np.array(["".join(p) for p in itertools.product(TINY, repeat=3)])
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    for trial in range(20):
        f = rng.normal(size=g.n_nodes)
        for model in (
            TransitionModel(rule="uniform"),
            TransitionModel(rule="power", beta=1.0),
            TransitionModel(rule="power", beta=3.0),
        ):
            bg = build_beneficial_graph(g, f, model)
            counts = np.diff(bg.indptr)
            # Absorbing exactly where out-degree is zero.
            assert np.array_equal(counts == 0, bg.is_absorbing)
            # Every edge strictly increases fitness -> acyclic.
            src = np.repeat(np.arange(bg.n_nodes), counts)
            assert np.all(bg.fitness[bg.indices] > bg.fitness[src])
