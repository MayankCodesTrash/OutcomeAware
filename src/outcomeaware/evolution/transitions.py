"""Adaptive-walk transition model on a mutational graph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from outcomeaware.data.graph import MutationalGraph

#: Floor on the beneficial-edge threshold, guarding against float noise in
#: fitness comparisons.  Fitness values here are O(1)-O(10) in magnitude, so
#: 1e-12 is far below any meaningful difference and far above float64 epsilon
#: on those scales.
DEFAULT_DELTA_ABS = 1e-12


@dataclass(frozen=True)
class TransitionModel:
    """Configuration of the adaptive walk."""

    rule: str = "power"
    beta: float = 1.0
    delta_abs: float = DEFAULT_DELTA_ABS
    delta_sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.rule not in ("uniform", "power"):
            raise ValueError(f"rule must be 'uniform' or 'power', got {self.rule!r}")
        if self.rule == "power" and not self.beta > 0:
            raise ValueError(
                f"beta must be strictly positive for rule='power', got {self.beta}. "
                "For an unweighted walk use rule='uniform'; beta=0 would give "
                "deleterious neighbours weight 1 because 0.0 ** 0 == 1.0."
            )
        if self.delta_abs < 0 or self.delta_sigma < 0:
            raise ValueError("thresholds must be non-negative to preserve acyclicity")

    def label(self) -> str:
        base = "uniform" if self.rule == "uniform" else f"power(beta={self.beta:g})"
        return f"{base}, delta_abs={self.delta_abs:g}, delta_sigma={self.delta_sigma:g}"


@dataclass
class BeneficialGraph:
    """Directed, acyclic beneficial-mutation graph with transition probabilities."""

    indptr: np.ndarray
    indices: np.ndarray
    probs: np.ndarray
    is_absorbing: np.ndarray
    fitness: np.ndarray
    model: TransitionModel
    #: Positions of this graph's retained edges within the PARENT mutational
    #: graph's directed edge array (same order as `MutationalGraph.indices`).
    #: Lets per-sample edge quantities be scattered onto a common index with a
    #: vectorised assignment instead of a per-edge Python loop.
    parent_edge_index: np.ndarray | None = None

    @property
    def n_nodes(self) -> int:
        return int(self.is_absorbing.shape[0])

    @property
    def n_beneficial_edges(self) -> int:
        return int(self.indices.shape[0])

    def out_neighbours(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.indptr[i], self.indptr[i + 1])
        return self.indices[s], self.probs[s]

    def local_optima(self) -> np.ndarray:
        return np.flatnonzero(self.is_absorbing)

    def beneficial_neighbour_counts(self) -> np.ndarray:
        return np.diff(self.indptr)


def build_beneficial_graph(
    graph: MutationalGraph,
    fitness: np.ndarray,
    model: TransitionModel,
    *,
    fitness_var: np.ndarray | None = None,
) -> BeneficialGraph:
    """Orient and weight the mutational graph under `model`."""
    fitness = np.asarray(fitness, dtype=np.float64)
    n = graph.n_nodes
    if fitness.shape[0] != n:
        raise ValueError("fitness length does not match the number of nodes")
    if model.delta_sigma > 0:
        if fitness_var is None:
            raise ValueError("delta_sigma > 0 requires fitness_var")
        fitness_var = np.asarray(fitness_var, dtype=np.float64)
        if fitness_var.shape[0] != n:
            raise ValueError("fitness_var length does not match the number of nodes")

    src = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    dst = graph.indices
    delta = fitness[dst] - fitness[src]

    tau = np.full(delta.shape[0], model.delta_abs, dtype=np.float64)
    if model.delta_sigma > 0:
        se = np.sqrt(fitness_var[src] + fitness_var[dst])
        tau = np.maximum(tau, model.delta_sigma * se)

    keep = delta > tau
    kept_positions = np.flatnonzero(keep)
    src, dst, delta = src[keep], dst[keep], delta[keep]

    if model.rule == "uniform":
        w = np.ones(delta.shape[0], dtype=np.float64)
    else:
        w = delta**model.beta

    # Re-build CSR over the retained directed edges.  `src` is already sorted
    # ascending because it came from a CSR traversal and boolean masking is
    # order-preserving.
    counts = np.bincount(src, minlength=n).astype(np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])

    denom = np.zeros(n, dtype=np.float64)
    np.add.at(denom, src, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = w / denom[src]
    if w.size and not np.all(np.isfinite(probs)):
        raise FloatingPointError(
            "non-finite transition probability; check for zero total weight "
            "(can happen if beta is large and Delta f underflows)"
        )

    is_absorbing = counts == 0

    bg = BeneficialGraph(
        indptr=indptr,
        indices=dst,
        probs=probs,
        is_absorbing=is_absorbing,
        fitness=fitness,
        model=model,
        parent_edge_index=kept_positions,
    )
    _assert_invariants(bg)
    return bg


def _assert_invariants(bg: BeneficialGraph) -> None:
    """Checks that make a silent probability leak impossible."""
    counts = np.diff(bg.indptr)
    if not np.array_equal(counts == 0, bg.is_absorbing):
        raise AssertionError("absorbing flag disagrees with out-degree")

    if bg.indices.size:
        sums = np.zeros(bg.n_nodes, dtype=np.float64)
        src = np.repeat(np.arange(bg.n_nodes, dtype=np.int64), counts)
        np.add.at(sums, src, bg.probs)
        live = ~bg.is_absorbing
        if not np.allclose(sums[live], 1.0, atol=1e-12):
            raise AssertionError("outgoing transition probabilities do not sum to 1")
        if np.any(bg.fitness[bg.indices] <= bg.fitness[src]):
            raise AssertionError(
                "a beneficial edge does not strictly increase fitness; "
                "acyclicity is not guaranteed"
            )
