"""Exact endpoint distributions for adaptive walks, by dynamic programming."""

from __future__ import annotations

import numpy as np

from outcomeaware.evolution.transitions import BeneficialGraph

#: Tolerance on sum(q) == 1.
MASS_TOL = 1e-9


def fitness_order(bg: BeneficialGraph) -> np.ndarray:
    """Node indices sorted by ascending fitness (stable, for reproducibility)."""
    return np.argsort(bg.fitness, kind="stable")


def endpoint_distribution(
    bg: BeneficialGraph,
    start: int,
    *,
    order: np.ndarray | None = None,
    prune: bool = True,
) -> dict[int, float]:
    """Exact endpoint distribution from a single start node."""
    if order is None:
        order = fitness_order(bg)

    n = bg.n_nodes
    mass = np.zeros(n, dtype=np.float64)
    mass[start] = 1.0
    out: dict[int, float] = {}

    sweep = order
    if prune:
        f_start = bg.fitness[start]
        # `order` is sorted by fitness, so the eligible suffix starts at the
        # first node whose fitness reaches f(start).
        lo = int(np.searchsorted(bg.fitness[order], f_start, side="left"))
        sweep = order[lo:]

    indptr, indices, probs = bg.indptr, bg.indices, bg.probs
    absorbing = bg.is_absorbing

    for u in sweep:
        m = mass[u]
        if m == 0.0:
            continue
        if absorbing[u]:
            out[int(u)] = out.get(int(u), 0.0) + float(m)
            continue
        lo_u, hi_u = indptr[u], indptr[u + 1]
        nbr = indices[lo_u:hi_u]
        mass[nbr] += m * probs[lo_u:hi_u]

    total = sum(out.values())
    if not abs(total - 1.0) <= MASS_TOL:
        raise AssertionError(
            f"endpoint probabilities sum to {total!r}, not 1 (start={start}). "
            "Probability mass leaked: check the beneficial/absorbing agreement."
        )
    if any(p < 0 for p in out.values()):
        raise AssertionError("negative endpoint probability")
    return out


def endpoint_distribution_and_traffic(
    bg: BeneficialGraph,
    start: int,
    *,
    order: np.ndarray | None = None,
) -> tuple[dict[int, float], np.ndarray]:
    """Endpoint distribution plus the expected traffic on every beneficial edge."""
    if order is None:
        order = fitness_order(bg)

    n = bg.n_nodes
    mass = np.zeros(n, dtype=np.float64)
    mass[start] = 1.0
    traffic = np.zeros(bg.indices.shape[0], dtype=np.float64)
    out: dict[int, float] = {}

    f_start = bg.fitness[start]
    lo = int(np.searchsorted(bg.fitness[order], f_start, side="left"))
    sweep = order[lo:]

    indptr, indices, probs = bg.indptr, bg.indices, bg.probs
    absorbing = bg.is_absorbing
    for u in sweep:
        m = mass[u]
        if m == 0.0:
            continue
        if absorbing[u]:
            out[int(u)] = out.get(int(u), 0.0) + float(m)
            continue
        lo_u, hi_u = indptr[u], indptr[u + 1]
        flow = m * probs[lo_u:hi_u]
        traffic[lo_u:hi_u] += flow
        mass[indices[lo_u:hi_u]] += flow

    total = sum(out.values())
    if not abs(total - 1.0) <= MASS_TOL:
        raise AssertionError(
            f"endpoint probabilities sum to {total!r}, not 1 (start={start})"
        )
    return out, traffic


def node_visit_probabilities(
    bg: BeneficialGraph, start: int, *, order: np.ndarray | None = None
) -> np.ndarray:
    """Probability that a walk from `start` ever visits each node."""
    if order is None:
        order = fitness_order(bg)
    n = bg.n_nodes
    mass = np.zeros(n, dtype=np.float64)
    mass[start] = 1.0
    visit = np.zeros(n, dtype=np.float64)
    f_start = bg.fitness[start]
    lo = int(np.searchsorted(bg.fitness[order], f_start, side="left"))
    for u in order[lo:]:
        m = mass[u]
        if m == 0.0:
            continue
        visit[u] += m
        if bg.is_absorbing[u]:
            continue
        lo_u, hi_u = bg.indptr[u], bg.indptr[u + 1]
        mass[bg.indices[lo_u:hi_u]] += m * bg.probs[lo_u:hi_u]
    return visit


def endpoint_distributions(
    bg: BeneficialGraph, starts: np.ndarray
) -> dict[int, dict[int, float]]:
    """Exact endpoint distributions for several starts, sharing one sort."""
    order = fitness_order(bg)
    return {int(s): endpoint_distribution(bg, int(s), order=order) for s in starts}


def as_dense(dist: dict[int, float], endpoint_index: dict[int, int]) -> np.ndarray:
    """Convert a sparse endpoint distribution to a dense vector."""
    v = np.zeros(len(endpoint_index), dtype=np.float64)
    for node, p in dist.items():
        pos = endpoint_index.get(node)
        if pos is None:
            raise KeyError(f"endpoint {node} is outside the shared support")
        v[pos] += p
    return v


def shared_support(dists: list[dict[int, float]]) -> dict[int, int]:
    """Build a node -> position map covering every endpoint seen in `dists`."""
    nodes = sorted({node for d in dists for node in d})
    return {node: i for i, node in enumerate(nodes)}


def entropy(dist: dict[int, float]) -> float:
    """Shannon entropy in nats of an endpoint distribution (clamped at 0)."""
    p = np.fromiter((v for v in dist.values() if v > 0), dtype=np.float64)
    return float(max(0.0, -(p * np.log(p)).sum()))


def top_mass(dist: dict[int, float], k: int = 1) -> float:
    """Total probability on the k most likely endpoints."""
    p = np.sort(np.fromiter(dist.values(), dtype=np.float64))[::-1]
    return float(p[:k].sum())


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0
    return float((p[mask] * np.log(p[mask] / q[mask])).sum())


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in nats (0 <= JS <= log 2)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("distributions must share a support")
    m = 0.5 * (p + q)
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
