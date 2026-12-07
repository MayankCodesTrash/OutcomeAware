"""Graph construction tests."""

import numpy as np
import pytest

from outcomeaware.data.gb1 import AA_ALPHABET
from outcomeaware.data.graph import (
    build_graph,
    decode_codes,
    encode_sequences,
    graph_diagnostics,
)

TINY = tuple("ACD")  # 3-letter alphabet for small exhaustive checks


def all_sequences(alphabet, length):
    import itertools

    return np.array(["".join(p) for p in itertools.product(alphabet, repeat=length)])


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def test_encode_decode_roundtrip():
    seqs = all_sequences(AA_ALPHABET, 2)
    codes = encode_sequences(seqs, AA_ALPHABET)
    assert codes.min() == 0 and codes.max() == 20**2 - 1
    assert np.unique(codes).size == codes.size
    back = decode_codes(codes, 2, AA_ALPHABET)
    assert np.array_equal(back, seqs)


def test_complete_space_graph_is_exactly_the_hamming_graph():
    seqs = all_sequences(TINY, 3)
    g = build_graph(seqs, alphabet=TINY, seq_length=3)

    assert g.n_nodes == len(TINY) ** 3
    assert g.n_possible_neighbours == 3 * (len(TINY) - 1)
    # Complete space: every node attains the theoretical maximum degree.
    assert np.all(g.degree() == g.n_possible_neighbours)
    assert np.all(g.complete_neighbourhood_mask())

    for i in range(g.n_nodes):
        nbr = g.neighbours(i)
        assert i not in nbr, "self-loop"
        assert np.unique(nbr).size == nbr.size, "duplicate edge"
        for j in nbr:
            assert hamming(seqs[i], seqs[j]) == 1


def test_edges_are_symmetric():
    seqs = all_sequences(TINY, 3)
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    for i in range(g.n_nodes):
        for j in g.neighbours(i):
            assert i in g.neighbours(int(j))


def test_degree_never_exceeds_theoretical_maximum_on_subsets():
    rng = np.random.default_rng(0)
    seqs = all_sequences(TINY, 3)
    keep = rng.choice(seqs.size, size=15, replace=False)
    g = build_graph(seqs[keep], alphabet=TINY, seq_length=3)
    assert g.degree().max() <= g.n_possible_neighbours
    assert np.all(g.measured_neighbour_count == g.degree())


def test_missing_neighbours_are_counted_not_invented():
    seqs = np.array(["AAA", "ACA", "ADA"])  # a star around AAA at position 1
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    i = g.index_of("AAA")
    assert sorted(g.sequences[g.neighbours(i)]) == ["ACA", "ADA"]
    # AAA has 6 theoretical neighbours but only 2 measured.
    assert g.measured_neighbour_count[i] == 2
    assert not g.complete_neighbourhood_mask()[i]


def test_diagnostics_reports_components():
    seqs = np.array(["AAA", "ACA", "DDD"])  # DDD is isolated
    g = build_graph(seqs, alphabet=TINY, seq_length=3)
    d = graph_diagnostics(g)
    assert d["n_connected_components"] == 2
    assert d["largest_component_size"] == 2


def test_rejects_character_outside_alphabet():
    with pytest.raises(ValueError):
        build_graph(np.array(["AAZ"]), alphabet=TINY, seq_length=3)
