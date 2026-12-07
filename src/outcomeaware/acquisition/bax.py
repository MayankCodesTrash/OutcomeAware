"""InfoBAX and PS-BAX, adapted to evolutionary endpoint prediction."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from outcomeaware.acquisition.scoring import sigma_apply
from outcomeaware.evolution.endpoints import endpoint_distribution, fitness_order
from outcomeaware.evolution.transitions import build_beneficial_graph

#: Jitter for the noiseless conditioning solve in the InfoBAX inner update.
#: Conditioning on exact function values makes the Gram matrix of the path
#: features singular whenever the path is larger than the feature dimension,
#: which it routinely is here (|e_A| can exceed d = 323).
PATH_JITTER = 1e-8


def walk_execution_path(graph, bg, start: int, rng: np.random.Generator,
                        *, max_steps: int | None = None) -> dict:
    """One adaptive-walk realisation and the genotypes its execution queried."""
    if max_steps is None:
        max_steps = int(bg.n_nodes) + 1
    indptr, indices, probs = bg.indptr, bg.indices, bg.probs
    absorbing = bg.is_absorbing

    u = int(start)
    visited = [u]
    steps = 0
    while not absorbing[u]:
        lo, hi = indptr[u], indptr[u + 1]
        cdf = np.cumsum(probs[lo:hi])
        j = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
        j = min(j, hi - lo - 1)
        u = int(indices[lo + j])
        visited.append(u)
        steps += 1
        if steps > max_steps:
            raise RuntimeError("adaptive walk exceeded the step bound")

    queried = set(visited)
    for v in visited:
        queried.update(map(int, graph.indices[graph.indptr[v]:graph.indptr[v + 1]]))
    return {
        "visited": np.asarray(visited, dtype=np.int64),
        "endpoint": int(visited[-1]),
        "queried": np.fromiter(sorted(queried), dtype=np.int64),
    }


def sample_execution_paths(model, bench, start: int, rule, n_paths: int, *,
                           seed: int) -> list[dict]:
    """Draw posterior landscapes and run the base algorithm on each."""
    landscapes = model.sample_joint(bench.sequences, n_paths, seed=seed)
    rng = np.random.default_rng(seed + 1)
    paths = []
    for i in range(landscapes.shape[0]):
        bg = build_beneficial_graph(bench.graph, landscapes[i], rule)
        paths.append(walk_execution_path(bench.graph, bg, start, rng))
    return paths


def infobax_scores(base, inflation: float, phi_cand: np.ndarray,
                   phi_paths: list[np.ndarray], obs_var: np.ndarray) -> np.ndarray:
    """InfoBAX expected information gain, execution-path form."""
    u0 = sigma_apply(base, phi_cand.T)
    v0 = np.einsum("ij,ji->i", phi_cand, u0) * inflation
    total = np.zeros(phi_cand.shape[0])

    for phi_j in phi_paths:
        sp = sigma_apply(base, phi_j.T) * inflation          # (d, m)
        gram = phi_j @ sp                                     # (m, m)
        gram[np.diag_indices_from(gram)] += PATH_JITTER * max(1.0, float(np.trace(gram)) / gram.shape[0])
        cross = phi_cand @ sp                                 # (C, m)
        try:
            c, low = cho_factor(gram, check_finite=False)
            reduction = np.einsum("ij,ij->i", cross, cho_solve((c, low), cross.T, check_finite=False).T)
        except np.linalg.LinAlgError:
            reduction = np.einsum("ij,ij->i", cross, np.linalg.pinv(gram) @ cross.T).T
        vj = np.maximum(v0 - reduction, 1e-300)
        total += 0.5 * np.log(vj + obs_var)

    return 0.5 * np.log(v0 + obs_var) - total / max(len(phi_paths), 1)


def psbax_endpoint_support(bench, landscape: np.ndarray, start: int, rule) -> np.ndarray:
    """Faithful PS-BAX target set: the reachable endpoints under one sample."""
    bg = build_beneficial_graph(bench.graph, landscape, rule)
    dist = endpoint_distribution(bg, int(start), order=fitness_order(bg))
    return np.fromiter(sorted(int(k) for k in dist), dtype=np.int64)


def psbax_select(target: np.ndarray, observed: np.ndarray, posterior_sd_of,
                 rng: np.random.Generator) -> int | None:
    """PS-BAX line 3: argmax posterior sd within the sampled target set."""
    free = np.setdiff1d(target, observed)
    if free.size == 0:
        return None
    sd = posterior_sd_of(free)
    best = np.flatnonzero(sd == sd.max())
    return int(free[best[0]])
