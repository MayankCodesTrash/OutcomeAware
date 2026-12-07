#!/usr/bin/env python3
"""Synthetic equal-traffic probe: convergent versus divergent branches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from numpy.polynomial.hermite_e import hermegauss  # noqa: E402

from gatekeeper_probe import (  # noqa: E402
    IDX,
    RULE,
    SEQS,
    endpoint_vector,
    make_graph,
)
from outcomeaware.acquisition.bax import infobax_scores, walk_execution_path  # noqa: E402
from outcomeaware.acquisition.scoring import moment_matrix, score_candidates  # noqa: E402
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution_and_traffic,
    fitness_order,
)
from outcomeaware.evolution.transitions import build_beneficial_graph  # noqa: E402


class OneHotEncoder:
    """phi(g) = e_g, so the 'parameters' are the 16 genotype fitnesses."""

    dimension = SEQS.size

    def transform(self, sequences):
        return np.eye(SEQS.size)[[IDX[str(s)] for s in sequences]]


class DirectPosterior:
    """Independent Gaussian posterior over genotype fitness."""

    def __init__(self, mean: np.ndarray, var: np.ndarray):
        self.encoder = OneHotEncoder()
        self._mu = np.asarray(mean, dtype=float)
        self._sd = np.sqrt(np.asarray(var, dtype=float))
        self._chol = (np.diag(1.0 / self._sd), True)   # precision = L L^T

    @property
    def parameter_mean(self):
        return self._mu

    def parameter_covariance(self):
        return np.diag(self._sd**2)

    def sample_joint(self, sequences, n_samples, *, seed=0, batch_size=256):
        z = np.random.default_rng(seed).standard_normal((n_samples, self._mu.size))
        phi = self.encoder.transform(sequences)
        return (self._mu + self._sd * z) @ phi.T


def designed_landscape() -> np.ndarray:
    f = np.full(SEQS.size, -3.0)
    for s, v in {
        "AAAA": 0.0,
        "BAAA": 1.0, "ABAA": 1.0,                   # the two first steps
        # BABB sits >2.5 prior sd above the hidden BABA's mean, so BABA cannot
        # overtake it and become an endpoint of its own (that would make the
        # branch divergent after all).
        "BABA": 2.0, "BAAB": 2.0, "BABB": 5.0,      # convergent: one peak
        "ABBA": 2.5, "ABAB": 2.5,                   # divergent: two peaks
    }.items():
        f[IDX[s]] = v
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--hidden-sd', type=float, default=1.5,
                    help='prior sd of the two unmeasured genotypes (default 1.5)')
    hidden_sd = ap.parse_args().hidden_sd

    graph = make_graph()
    truth = designed_landscape()
    start, n = IDX["AAAA"], SEQS.size

    ref = endpoint_vector(truth, graph, start, n)
    print("reference endpoint probabilities (true landscape):")
    for a in np.flatnonzero(ref):
        print(f"    {SEQS[a]:5s} {ref[a]:.4f}")

    conv, div = IDX["BABA"], IDX["ABBA"]
    hidden = {conv, div}
    obs_idx = np.array([i for i in range(n) if i not in hidden])

    # Observed genotypes are pinned near their values. Each hidden genotype is
    # N(1.0, hidden_sd^2): the mean equals its parent's fitness, so it is beneficial
    # with probability 1/2, identically for the convergent and divergent branch.
    obs_var = 0.04                          # noise of the candidate measurement
    mean, var = truth.copy(), np.full(n, 0.01)
    for h in hidden:
        mean[h], var[h] = 1.0, hidden_sd**2
    base = DirectPosterior(mean, var)
    enc = base.encoder
    d = enc.dimension
    print(f"\n{obs_idx.size} genotypes observed, {len(hidden)} unmeasured "
          f"(prior N(1.0, {hidden_sd}^2) each)")

    # ---- posterior edge traffic -------------------------------------------
    M = 4000
    draws = base.sample_joint(SEQS, M, seed=1)
    src = np.repeat(np.arange(n), np.diff(graph.indptr))
    dst = graph.indices
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    traffic = np.zeros(src.size)
    for m in range(M):
        bg = build_beneficial_graph(graph, draws[m], RULE)
        _, tr = endpoint_distribution_and_traffic(bg, start, order=fitness_order(bg))
        s = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
        for a, b, t in zip(s, bg.indices, tr):
            traffic[slot[(int(a), int(b))]] += t
    traffic /= M

    def edge(a, b):
        return next(e for e in range(src.size)
                    if src[e] == IDX[a] and dst[e] == IDX[b])

    pairs = {"convergent": ("BAAA", "BABA"), "divergent": ("ABAA", "ABBA")}
    print("\nexpected edge traffic into the candidate:")
    for k, (a, b) in pairs.items():
        print(f"    {k:11s} {a}->{b}  {traffic[edge(a, b)]:.4f}")

    # ---- candidate scores --------------------------------------------------
    cands = np.array([conv, div])
    phi_c = enc.transform(SEQS[cands])
    s2 = np.full(cands.size, obs_var)
    dphi = enc.transform(SEQS[dst]) - enc.transform(SEQS[src])
    oa = score_candidates(base, phi_c, moment_matrix(dphi, traffic), s2)

    paths = []
    for m in range(32):
        bg = build_beneficial_graph(graph, draws[m], RULE)
        paths.append(enc.transform(SEQS[walk_execution_path(
            graph, bg, start, np.random.default_rng(100 + m))["queried"]]))
    ib = infobax_scores(base, 1.0, phi_c, paths, s2)

    # ---- independent reference R(c) ---------------------------------------
    rng = np.random.default_rng(0)
    nodes, weights = hermegauss(9)
    weights = weights / weights.sum()
    sigma, mu = base.parameter_covariance(), base.parameter_mean
    K = 1500
    eps = rng.standard_normal((K, d))
    phi_all = enc.transform(SEQS)

    reduction = np.zeros(cands.size)
    for j in range(cands.size):
        p = phi_c[j]
        sig_p = sigma @ p
        den = float(p @ sig_p) + obs_var
        gain = sig_p / den
        post_chol = np.linalg.cholesky(
            sigma - np.outer(sig_p, sig_p) / den + 1e-12 * np.eye(d))
        means = np.zeros((nodes.size, n))
        for q, z in enumerate(nodes):
            y = float(p @ mu) + np.sqrt(den) * z
            theta = (mu + gain * (y - float(p @ mu)))[None, :] + eps @ post_chol.T
            land = theta @ phi_all.T
            means[q] = np.mean([endpoint_vector(land[k], graph, start, n)
                                for k in range(K)], axis=0)
        emean = (weights[:, None] * means).sum(axis=0)
        reduction[j] = float((weights[:, None] * (means - emean) ** 2).sum())

    # ---- report ------------------------------------------------------------
    role = ["convergent", "divergent"]
    print("\ncandidate comparison:")
    print(f"    {'candidate':8s} {'role':11s} {'OA-Path':>12s} {'InfoBAX-Path':>14s}"
          f" {'R(c) exact':>12s}")
    for j, c in enumerate(cands):
        print(f"    {SEQS[c]:8s} {role[j]:11s} {oa[j]:12.6f} {ib[j]:14.6f}"
              f" {reduction[j]:12.6f}")

    ratio = lambda v: v[1] / v[0] if v[0] > 0 else float("inf")  # noqa: E731
    print("\ndivergent / convergent score ratio  (1.0 = cannot tell them apart):")
    print(f"    OA-Path       {ratio(oa):8.2f}")
    print(f"    InfoBAX-Path  {ratio(ib):8.2f}")
    print(f"    R(c) exact    {ratio(reduction):8.2f}")

    tr_c, tr_d = traffic[edge(*pairs['convergent'])], traffic[edge(*pairs['divergent'])]
    equal_traffic = abs(tr_c - tr_d) <= 0.1 * max(tr_c, tr_d)
    blind = abs(np.log(ratio(oa) / ratio(reduction))) > np.log(2.0)
    print(f"\nedge traffic equal within 10%:                     {equal_traffic}")
    print(f"OA-Path ratio off from the reference by more than 2x: {blind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
