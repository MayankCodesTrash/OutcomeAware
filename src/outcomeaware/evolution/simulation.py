"""Monte Carlo adaptive-walk simulation, as an independent check on the DP."""

from __future__ import annotations

import numpy as np

from outcomeaware.evolution.transitions import BeneficialGraph


def default_tolerance(n_walks: int, sigmas: float = 4.0) -> float:
    """Worst-case per-endpoint agreement bound at `sigmas` standard errors."""
    return float(sigmas * 0.5 / np.sqrt(n_walks))


def simulate_walks(
    bg: BeneficialGraph,
    start: int,
    n_walks: int,
    *,
    seed: int = 0,
    max_steps: int | None = None,
) -> np.ndarray:
    """Simulate `n_walks` independent adaptive walks from `start`."""
    rng = np.random.default_rng(seed)
    if max_steps is None:
        # A walk cannot revisit a node (fitness strictly increases), so the
        # number of distinct fitness levels bounds the path length.
        max_steps = bg.n_nodes + 1

    indptr, indices, probs = bg.indptr, bg.indices, bg.probs
    absorbing = bg.is_absorbing
    out = np.empty(n_walks, dtype=np.int64)

    for i in range(n_walks):
        u = int(start)
        steps = 0
        while not absorbing[u]:
            lo, hi = indptr[u], indptr[u + 1]
            cdf = np.cumsum(probs[lo:hi])
            j = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
            j = min(j, hi - lo - 1)
            u = int(indices[lo + j])
            steps += 1
            if steps > max_steps:
                raise RuntimeError(
                    "adaptive walk exceeded the step bound, which should be "
                    "impossible on an acyclic beneficial graph"
                )
        out[i] = u
    return out


def mc_endpoint_distribution(
    bg: BeneficialGraph, start: int, n_walks: int, *, seed: int = 0
) -> dict[int, float]:
    """Empirical endpoint distribution from simulation."""
    ends = simulate_walks(bg, start, n_walks, seed=seed)
    nodes, counts = np.unique(ends, return_counts=True)
    return {int(k): float(c) / n_walks for k, c in zip(nodes, counts)}


def compare_exact_mc(
    exact: dict[int, float], mc: dict[int, float]
) -> dict[str, float]:
    """Max absolute discrepancy and total variation distance between the two."""
    keys = sorted(set(exact) | set(mc))
    p = np.array([exact.get(k, 0.0) for k in keys])
    q = np.array([mc.get(k, 0.0) for k in keys])
    return {
        "max_abs_discrepancy": float(np.abs(p - q).max()) if keys else 0.0,
        "total_variation": float(0.5 * np.abs(p - q).sum()),
        "n_endpoints_exact": float(len(exact)),
        "n_endpoints_mc": float(len(mc)),
    }
