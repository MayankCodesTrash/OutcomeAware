#!/usr/bin/env python3
"""synthetic gatekeeper probe."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from numpy.polynomial.hermite_e import hermegauss  # noqa: E402

from outcomeaware.acquisition.bax import infobax_scores, walk_execution_path  # noqa: E402
from outcomeaware.acquisition.scoring import (  # noqa: E402
    moment_matrix,
    score_candidates,
    sigma_apply,
)
from outcomeaware.data.graph import build_graph  # noqa: E402
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution_and_traffic,
    fitness_order,
)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel,
    build_beneficial_graph,
)
from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec  # noqa: E402
from outcomeaware.models.features import FeatureEncoder  # noqa: E402

RULE = TransitionModel(rule="uniform", delta_abs=1e-12, delta_sigma=0.0)
ALPHA = ("A", "B")
L = 4
SEQS = np.array(["".join(p) for p in itertools.product(ALPHA, repeat=L)])
RESIDUES = tuple((ALPHA[0], ALPHA[1]) for _ in range(L))
IDX = {s: i for i, s in enumerate(SEQS)}


def make_graph():
    g = build_graph(SEQS, alphabet=ALPHA, seq_length=L)
    return g


def designed_landscape() -> np.ndarray:
    """A main uphill route plus a gated side branch."""
    f = np.full(SEQS.size, -3.0)
    f[IDX["AAAA"]] = 0.00
    f[IDX["BAAA"]] = 1.00
    f[IDX["BBAA"]] = 2.00
    f[IDX["BBBA"]] = 3.00          # dominant endpoint
    f[IDX["BABA"]] = 1.05          # the gatekeeper: just above BAAA
    f[IDX["BABB"]] = 2.50          # distinct endpoint behind the gatekeeper
    # Everything else is deep and absorbing-free, so walks stay on these routes.
    return f


def endpoint_vector(f: np.ndarray, graph, start: int, n: int) -> np.ndarray:
    bg = build_beneficial_graph(graph, f, RULE)
    dist, _ = endpoint_distribution_and_traffic(bg, start, order=fitness_order(bg))
    out = np.zeros(n)
    for k, v in dist.items():
        out[int(k)] = v
    return out


def main() -> int:
    graph = make_graph()
    truth = designed_landscape()
    start = IDX["AAAA"]
    n = SEQS.size

    ref = endpoint_vector(truth, graph, start, n)
    print("reference endpoint probabilities (true landscape):")
    for a in np.flatnonzero(ref):
        print(f"    {SEQS[a]:5s} {ref[a]:.4f}")

    # Observe the main route and most of the space, leaving the gatekeeper and
    # a competing high-traffic candidate unmeasured.
    gate = IDX["BABA"]
    rival = IDX["BBAA"]          # on the dominant route, high traffic
    behind = IDX["BABB"]
    hidden = {gate, rival, behind}
    obs_idx = np.array([i for i in range(n) if i not in hidden])

    enc = FeatureEncoder(RESIDUES, order=2)
    obs_var = 0.04
    base = BayesianLinearFitness(encoder=enc, prior=PriorSpec()).fit(
        SEQS[obs_idx], truth[obs_idx], np.full(obs_idx.size, obs_var)
    )
    d = enc.dimension
    print(f"\nfeature dimension {d}, {obs_idx.size} observed, "
          f"{len(hidden)} unmeasured")

    # ---- posterior traffic -------------------------------------------------
    rng = np.random.default_rng(0)
    M = 4000
    draws = base.sample_joint(SEQS, M, seed=1)
    src = np.repeat(np.arange(n), np.diff(graph.indptr))
    dst = graph.indices
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    traffic = np.zeros(src.size)
    for m in range(M):
        bg = build_beneficial_graph(graph, draws[m], RULE)
        _, tr = endpoint_distribution_and_traffic(
            bg, start, order=fitness_order(bg))
        s = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
        for a, b, t in zip(s, bg.indices, tr):
            traffic[slot[(int(a), int(b))]] += t
    traffic /= M

    def edge_label(e):
        return f"{SEQS[src[e]]}->{SEQS[dst[e]]}"

    gate_edges = [e for e in range(src.size)
                  if (src[e] == IDX["BAAA"] and dst[e] == gate)
                  or (src[e] == gate and dst[e] == behind)]
    main_edges = [e for e in range(src.size)
                  if (src[e] == IDX["BAAA"] and dst[e] == rival)
                  or (src[e] == rival and dst[e] == IDX["BBBA"])]
    print("\nexpected edge traffic:")
    for e in main_edges:
        print(f"    main       {edge_label(e):16s} {traffic[e]:.4f}")
    for e in gate_edges:
        print(f"    gatekeeper {edge_label(e):16s} {traffic[e]:.4f}")

    # ---- candidates --------------------------------------------------------
    cands = np.array(sorted(hidden))
    phi_c = enc.transform(SEQS[cands])
    s2 = np.full(cands.size, obs_var)
    dphi = enc.transform(SEQS[dst]) - enc.transform(SEQS[src])

    oa = score_candidates(base, phi_c, moment_matrix(dphi, traffic), s2)

    paths = []
    for m in range(32):
        bg = build_beneficial_graph(graph, draws[m], RULE)
        paths.append(enc.transform(
            SEQS[walk_execution_path(graph, bg, start,
                                     np.random.default_rng(100 + m))["queried"]]))
    ib = infobax_scores(base, 1.0, phi_c, paths, s2)

    # ---- independent reference: R(c) --------------------------------------
    nodes, weights = hermegauss(9)
    weights = weights / weights.sum()
    sigma = base.parameter_covariance()
    mu = base.parameter_mean
    K = 1500
    eps = rng.standard_normal((K, d))
    chol = np.linalg.cholesky(sigma + 1e-12 * np.eye(d))
    phi_all = enc.transform(SEQS)

    reduction = np.zeros(cands.size)
    for j, c in enumerate(cands):
        p = phi_c[j]
        sig_p = sigma @ p
        den = float(p @ sig_p) + obs_var
        pred_sd = np.sqrt(den)
        gain = sig_p / den                       # Kalman gain for this measurement
        post_cov = sigma - np.outer(sig_p, sig_p) / den
        post_chol = np.linalg.cholesky(post_cov + 1e-12 * np.eye(d))
        means = np.zeros((nodes.size, n))
        for q, z in enumerate(nodes):
            y = float(p @ mu) + pred_sd * z      # a quadrature draw of y_c
            mu_y = mu + gain * (y - float(p @ mu))
            theta = mu_y[None, :] + eps @ post_chol.T
            land = theta @ phi_all.T
            acc = np.zeros(n)
            for k in range(K):
                acc += endpoint_vector(land[k], graph, start, n)
            means[q] = acc / K
        emean = (weights[:, None] * means).sum(axis=0)
        reduction[j] = float((weights[:, None] * (means - emean) ** 2).sum())

    print("\ncandidate comparison (rank 1 = best by that criterion):")
    print(f"    {'candidate':8s} {'role':12s} {'OA-Path':>12s} {'InfoBAX-Path':>14s}"
          f" {'R(c) exact':>12s}")
    role = {gate: "GATEKEEPER", rival: "main route", behind: "behind gate"}
    for j, c in enumerate(cands):
        print(f"    {SEQS[c]:8s} {role[int(c)]:12s} {oa[j]:12.6f} {ib[j]:14.6f}"
              f" {reduction[j]:12.6f}")

    def ranks(v):
        return {int(cands[i]): int(np.sum(v > v[i])) + 1 for i in range(v.size)}

    ro, ri, rr = ranks(oa), ranks(ib), ranks(reduction)
    print("\n    ranks            OA-Path  InfoBAX-Path  R(c)")
    for c in cands:
        print(f"    {SEQS[c]:8s} {role[int(c)]:12s} {ro[int(c)]:7d} "
              f"{ri[int(c)]:13d} {rr[int(c)]:5d}")

    verdict = ro[gate] > rr[gate]
    print(f"\nOutcomeAware-Path underweights the gatekeeper: {verdict}")
    print(f"  OA-Path rank {ro[gate]}, reference rank {rr[gate]}, "
          f"InfoBAX-Path rank {ri[gate]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
