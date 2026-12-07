"""Benchmark sublandscape construction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from outcomeaware.data.gb1 import AA_ALPHABET
from outcomeaware.data.graph import MutationalGraph, build_graph


@dataclass
class Slice:
    """A combinatorially complete sublandscape."""

    name: str
    kind: str
    residues: tuple[tuple[str, ...], ...]
    sequences: np.ndarray
    parent_index: np.ndarray
    graph: MutationalGraph
    fitness: np.ndarray
    fitness_var: np.ndarray
    starts: dict[str, int] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.sequences.shape[0])

    def summary(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "residues_per_position": ["".join(r) for r in self.residues],
            "n_nodes": self.n_nodes,
            "n_undirected_edges": self.graph.n_edges,
            "expected_nodes": int(np.prod([len(r) for r in self.residues])),
            "theoretical_max_degree": self.graph.n_possible_neighbours,
            "all_nodes_measured": True,
            "internally_complete": bool(
                np.all(
                    self.graph.degree() == self.graph.n_possible_neighbours
                )
            ),
        }


def enumerate_slice_sequences(residues: tuple[tuple[str, ...], ...]) -> np.ndarray:
    """All sequences in the Cartesian product of per-position residue sets."""
    grids = np.meshgrid(*[np.arange(len(r)) for r in residues], indexing="ij")
    flat = [g.ravel() for g in grids]
    out = np.empty(flat[0].shape[0], dtype=object)
    letters = [np.array(r, dtype="<U1") for r in residues]
    cols = [letters[i][flat[i]] for i in range(len(residues))]
    for i in range(out.shape[0]):
        out[i] = "".join(c[i] for c in cols)
    return np.array(out.tolist())


def find_complete_alphabet_slice(
    sequences: np.ndarray,
    k: int,
    *,
    seq_length: int = 4,
    required: str | None = None,
    n_trials: int = 4000,
    seed: int = 0,
) -> tuple[tuple[str, ...], ...] | None:
    """Search for a k-residue-per-position slice whose k^L genotypes are all measured."""
    rng = np.random.default_rng(seed)
    measured = set(sequences.tolist())

    # Per-position residue pools, ordered by how often each residue appears in
    # measured genotypes: frequent residues are likelier to complete a slice.
    pools = []
    for pos in range(seq_length):
        chars, counts = np.unique([s[pos] for s in sequences], return_counts=True)
        order = np.argsort(-counts)
        pools.append([str(c) for c in chars[order]])

    for _ in range(n_trials):
        residues = []
        for pos in range(seq_length):
            pool = pools[pos]
            must = [required[pos]] if required else []
            # Sample from the most common residues, biased to the head of the pool.
            head = [c for c in pool[: max(k + 6, 12)] if c not in must]
            if len(head) < k - len(must):
                return None
            pick = list(rng.choice(head, size=k - len(must), replace=False))
            residues.append(tuple(must + [str(p) for p in pick]))
        residues_t = tuple(residues)
        seqs = enumerate_slice_sequences(residues_t)
        if all(s in measured for s in seqs):
            return residues_t
    return None


def build_slice(
    name: str,
    kind: str,
    residues: tuple[tuple[str, ...], ...],
    parent_sequences: np.ndarray,
    parent_fitness: np.ndarray,
    parent_fitness_var: np.ndarray,
    *,
    starts: dict[str, str] | None = None,
) -> Slice:
    """Materialise a slice, verifying that every member genotype was measured."""
    seqs = enumerate_slice_sequences(residues)
    pos_of = {s: i for i, s in enumerate(parent_sequences.tolist())}
    missing = [s for s in seqs if s not in pos_of]
    if missing:
        raise ValueError(
            f"slice {name} is not fully measured: {len(missing)} of {len(seqs)} "
            f"genotypes absent (e.g. {missing[:5]})"
        )
    parent_index = np.array([pos_of[s] for s in seqs], dtype=np.int64)

    # The slice has its own alphabet per position, so build its graph over a
    # compacted encoding rather than the 20-letter one.
    alphabet = tuple(sorted({c for r in residues for c in r}))
    if any(len(set(r)) != len(r) for r in residues):
        raise ValueError("duplicate residues within a position")
    graph = _build_slice_graph(seqs, residues)

    sl = Slice(
        name=name,
        kind=kind,
        residues=residues,
        sequences=seqs,
        parent_index=parent_index,
        graph=graph,
        fitness=parent_fitness[parent_index],
        fitness_var=parent_fitness_var[parent_index],
    )
    if starts:
        idx = {s: i for i, s in enumerate(seqs.tolist())}
        sl.starts = {
            label: idx[seq] for label, seq in starts.items() if seq in idx
        }
    del alphabet
    return sl


def _build_slice_graph(
    seqs: np.ndarray, residues: tuple[tuple[str, ...], ...]
) -> MutationalGraph:
    """Graph over a slice, where each position has its own residue set."""
    k = len(residues[0])
    if any(len(r) != k for r in residues):
        raise ValueError("alphabet slices require the same k at every position")
    # Map each position's residues onto the first k letters of a synthetic
    # alphabet, so a single mixed-radix encoding applies.
    synthetic = tuple(AA_ALPHABET[:k])
    per_pos_map = [
        {res: synthetic[i] for i, res in enumerate(r)} for r in residues
    ]
    relabelled = np.array(
        ["".join(per_pos_map[p][s[p]] for p in range(len(residues))) for s in seqs]
    )
    g = build_graph(relabelled, alphabet=synthetic, seq_length=len(residues))
    # Restore the true identifiers; adjacency is unchanged by relabelling.
    return MutationalGraph(
        sequences=seqs,
        codes=g.codes,
        indptr=g.indptr,
        indices=g.indices,
        n_possible_neighbours=g.n_possible_neighbours,
        measured_neighbour_count=g.measured_neighbour_count,
        seq_length=g.seq_length,
        alphabet_size=g.alphabet_size,
    )


def build_position_slice(
    name: str,
    vary_positions: tuple[int, ...],
    background: str,
    parent_sequences: np.ndarray,
    parent_fitness: np.ndarray,
    parent_fitness_var: np.ndarray,
    *,
    alphabet: tuple[str, ...] = AA_ALPHABET,
) -> Slice:
    """Slice that varies `vary_positions` over the FULL alphabet, fixing the rest."""
    L = len(background)
    vary = tuple(sorted(vary_positions))
    fixed = tuple(p for p in range(L) if p not in vary)

    seqs = []
    for combo in _product(alphabet, len(vary)):
        chars = list(background)
        for p, c in zip(vary, combo):
            chars[p] = c
        seqs.append("".join(chars))
    seqs = np.array(seqs)

    pos_of = {s: i for i, s in enumerate(parent_sequences.tolist())}
    missing = [s for s in seqs if s not in pos_of]
    if missing:
        raise ValueError(
            f"position slice {name} is not fully measured: {len(missing)} of "
            f"{len(seqs)} genotypes absent (e.g. {missing[:5]})"
        )
    parent_index = np.array([pos_of[s] for s in seqs], dtype=np.int64)

    projected = np.array(["".join(s[p] for p in vary) for s in seqs])
    g = build_graph(projected, alphabet=alphabet, seq_length=len(vary))
    graph = MutationalGraph(
        sequences=seqs,
        codes=g.codes,
        indptr=g.indptr,
        indices=g.indices,
        n_possible_neighbours=g.n_possible_neighbours,
        measured_neighbour_count=g.measured_neighbour_count,
        seq_length=g.seq_length,
        alphabet_size=g.alphabet_size,
    )
    residues = tuple(
        tuple(alphabet) if p in vary else (background[p],) for p in range(L)
    )
    sl = Slice(
        name=name,
        kind=f"positions(vary={vary},fixed={fixed},background={background})",
        residues=residues,
        sequences=seqs,
        parent_index=parent_index,
        graph=graph,
        fitness=parent_fitness[parent_index],
        fitness_var=parent_fitness_var[parent_index],
    )
    idx = {s: i for i, s in enumerate(seqs.tolist())}
    if background in idx:
        sl.starts = {"background": idx[background]}
    return sl


def _product(alphabet: tuple[str, ...], repeat: int):
    import itertools

    return itertools.product(alphabet, repeat=repeat)


def find_complete_position_slices(
    parent_sequences: np.ndarray,
    background: str,
    n_vary: int,
    *,
    alphabet: tuple[str, ...] = AA_ALPHABET,
) -> list[tuple[int, ...]]:
    """All position subsets of size `n_vary` whose full product is measured."""
    import itertools

    measured = set(parent_sequences.tolist())
    L = len(background)
    out = []
    for vary in itertools.combinations(range(L), n_vary):
        ok = True
        for combo in itertools.product(alphabet, repeat=n_vary):
            chars = list(background)
            for p, c in zip(vary, combo):
                chars[p] = c
            if "".join(chars) not in measured:
                ok = False
                break
        if ok:
            out.append(vary)
    return out


def boundary_report(
    sl: Slice,
    parent_graph: MutationalGraph,
    parent_fitness: np.ndarray,
    slice_local_optima: np.ndarray | None = None,
) -> dict:
    """Quantify what restricting evolution to the slice hides."""
    in_slice = np.zeros(parent_graph.n_nodes, dtype=bool)
    in_slice[sl.parent_index] = True

    escapes = np.zeros(sl.n_nodes, dtype=np.int64)
    unmeasured_nbrs = np.zeros(sl.n_nodes, dtype=np.int64)
    for i, p in enumerate(sl.parent_index):
        nbr = parent_graph.neighbours(int(p))
        outside = nbr[~in_slice[nbr]]
        escapes[i] = int(np.sum(parent_fitness[outside] > parent_fitness[p]))
        unmeasured_nbrs[i] = int(
            parent_graph.n_possible_neighbours
            - parent_graph.measured_neighbour_count[int(p)]
        )

    out = {
        "nodes": sl.n_nodes,
        "mean_external_fitter_neighbours": float(escapes.mean()),
        "max_external_fitter_neighbours": int(escapes.max()),
        "nodes_with_no_external_fitter_neighbour": int(np.sum(escapes == 0)),
        "mean_unmeasured_parent_neighbours": float(unmeasured_nbrs.mean()),
        "max_unmeasured_parent_neighbours": int(unmeasured_nbrs.max()),
        "note": (
            "Counts are per slice node, over the parent (full measured) graph. "
            "'External fitter neighbours' are escape routes the restricted "
            "process forbids by construction; they do not indicate a data "
            "defect, but they do bound how far slice endpoints may differ from "
            "full-landscape endpoints."
        ),
    }

    if slice_local_optima is not None:
        opt = np.asarray(slice_local_optima, dtype=np.int64)
        survives = escapes[opt] == 0
        out["slice_local_optima"] = int(opt.size)
        out["slice_local_optima_also_optimal_in_parent"] = int(survives.sum())
        out["slice_optima_survival_fraction"] = (
            float(survives.mean()) if opt.size else 0.0
        )
        out["slice_optima_survival_note"] = (
            "A slice-local optimum 'survives' when no measured neighbour "
            "outside the slice is fitter, i.e. it is also a local optimum of "
            "the full measured landscape. A low survival fraction means the "
            "slice's halting points are artefacts of the restriction, so slice "
            "endpoint distributions characterise the restricted process only."
        )
    return out
