"""Mutational graph construction for fixed-length categorical sequence spaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from outcomeaware.data.gb1 import AA_ALPHABET


def encode_sequences(sequences: np.ndarray, alphabet: tuple[str, ...] = AA_ALPHABET) -> np.ndarray:
    """Encode sequences as mixed-radix integers, most significant position first."""
    a = len(alphabet)
    lookup = np.full(256, -1, dtype=np.int64)
    for i, ch in enumerate(alphabet):
        lookup[ord(ch)] = i
    arr = np.frombuffer("".join(sequences.tolist()).encode("ascii"), dtype=np.uint8)
    L = len(sequences[0])
    digits = lookup[arr].reshape(-1, L)
    if (digits < 0).any():
        raise ValueError("sequence contains a character outside the alphabet")
    place = a ** np.arange(L - 1, -1, -1, dtype=np.int64)
    return digits @ place


def decode_codes(codes: np.ndarray, length: int, alphabet: tuple[str, ...] = AA_ALPHABET) -> np.ndarray:
    """Inverse of `encode_sequences`."""
    a = len(alphabet)
    letters = np.array(alphabet, dtype="<U1")
    out = np.empty((codes.shape[0], length), dtype="<U1")
    rem = codes.astype(np.int64).copy()
    for pos in range(length - 1, -1, -1):
        out[:, pos] = letters[rem % a]
        rem //= a
    return np.array(["".join(row) for row in out])


@dataclass
class MutationalGraph:
    """Undirected single-mutation graph over a set of observed genotypes."""

    sequences: np.ndarray
    codes: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    n_possible_neighbours: int
    measured_neighbour_count: np.ndarray
    seq_length: int
    alphabet_size: int

    @property
    def n_nodes(self) -> int:
        return int(self.sequences.shape[0])

    @property
    def n_edges(self) -> int:
        """Number of undirected edges."""
        return int(self.indices.shape[0] // 2)

    def neighbours(self, i: int) -> np.ndarray:
        return self.indices[self.indptr[i] : self.indptr[i + 1]]

    def degree(self) -> np.ndarray:
        return np.diff(self.indptr)

    def index_of(self, sequence: str) -> int:
        hits = np.flatnonzero(self.sequences == sequence)
        if hits.size != 1:
            raise KeyError(f"{sequence!r} is not a node of this graph")
        return int(hits[0])

    def complete_neighbourhood_mask(self) -> np.ndarray:
        """True where every theoretical neighbour of the node was measured."""
        return self.measured_neighbour_count == self.n_possible_neighbours


def build_graph(
    sequences: np.ndarray,
    *,
    alphabet: tuple[str, ...] = AA_ALPHABET,
    seq_length: int | None = None,
) -> MutationalGraph:
    """Build the single-mutation graph over `sequences`."""
    sequences = np.asarray(sequences).astype(str)
    L = seq_length if seq_length is not None else len(sequences[0])
    a = len(alphabet)
    codes = encode_sequences(sequences, alphabet)

    # Dense code -> node-index table over the complete space.
    space = a**L
    present = np.full(space, -1, dtype=np.int64)
    present[codes] = np.arange(codes.shape[0], dtype=np.int64)

    max_deg = L * (a - 1)
    n = codes.shape[0]

    cand = _candidate_neighbour_codes(codes, L, a)
    mapped = present[cand]
    valid = mapped >= 0
    measured_neighbour_count = valid.sum(axis=1).astype(np.int64)

    deg = measured_neighbour_count
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    indices = mapped[valid].astype(np.int64)

    return MutationalGraph(
        sequences=sequences,
        codes=codes,
        indptr=indptr,
        indices=indices,
        n_possible_neighbours=max_deg,
        measured_neighbour_count=measured_neighbour_count,
        seq_length=L,
        alphabet_size=a,
    )


def _candidate_neighbour_codes(codes: np.ndarray, L: int, a: int) -> np.ndarray:
    """(N, L*(a-1)) array of all single-substitution neighbour codes."""
    n = codes.shape[0]
    out = np.empty((n, L * (a - 1)), dtype=np.int64)
    col = 0
    for pos in range(L):
        place = a ** (L - 1 - pos)
        digit = (codes // place) % a
        base = codes - digit * place
        for k in range(1, a):
            alt = (digit + k) % a  # cycles through the a-1 other residues
            out[:, col] = base + alt * place
            col += 1
    return out


def graph_diagnostics(graph: MutationalGraph) -> dict:
    """Completeness and connectivity diagnostics."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csgraph

    deg = graph.degree()
    complete = graph.complete_neighbourhood_mask()
    n = graph.n_nodes

    adj = sp.csr_matrix(
        (np.ones(graph.indices.shape[0], dtype=np.int8), graph.indices, graph.indptr),
        shape=(n, n),
    )
    n_comp, labels = csgraph.connected_components(adj, directed=False)
    _, comp_sizes = np.unique(labels, return_counts=True)

    return {
        "n_nodes": n,
        "n_undirected_edges": graph.n_edges,
        "theoretical_max_degree": graph.n_possible_neighbours,
        "degree": {
            "min": int(deg.min()),
            "max": int(deg.max()),
            "mean": float(deg.mean()),
            "median": float(np.median(deg)),
        },
        "measured_neighbour_fraction_mean": float(
            deg.mean() / graph.n_possible_neighbours
        ),
        "nodes_with_complete_neighbourhood": int(complete.sum()),
        "fraction_with_complete_neighbourhood": float(complete.mean()),
        "n_connected_components": int(n_comp),
        "largest_component_size": int(comp_sizes.max()),
        "component_size_distribution": {
            str(int(s)): int(c)
            for s, c in zip(*np.unique(comp_sizes, return_counts=True))
        },
    }
