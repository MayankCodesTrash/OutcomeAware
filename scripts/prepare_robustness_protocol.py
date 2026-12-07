#!/usr/bin/env python3
"""prepare and freeze the within-protein robustness protocol."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from outcomeaware.acquisition.engine import (  # noqa: E402
    fit_frozen_model,
    reference_distribution,
)
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution,
    entropy,
    fitness_order,
)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel,
    build_beneficial_graph,
)
from outcomeaware.experiments.endpoint_posterior import posterior_endpoints  # noqa: E402
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402

OUT = ROOT / "results/phase3b_robust"
SLICE = "alphabet_k6"
TARGET_PERCENTILES = (25.0, 50.0, 75.0)
MIN_ENDPOINTS = 2
MIN_ENTROPY_NATS = 0.30
BUDGET_FRACTION = 0.125
N_TRAFFIC = 64
N_EVAL = 256
N_PATHS = 20
METHODS = ("path_relevance", "infobax", "psbax_path", "max_variance",
           "random", "permuted_traffic")
HASHED = (
    "configs/phase3b_robust.yaml",
    "scripts/run_phase3b_robust.py",
    "src/outcomeaware/acquisition/engine.py",
    "src/outcomeaware/acquisition/methods.py",
    "src/outcomeaware/acquisition/scoring.py",
    "src/outcomeaware/acquisition/bax.py",
    "src/outcomeaware/models/bayeslin.py",
    "src/outcomeaware/evolution/endpoints.py",
    "src/outcomeaware/evolution/transitions.py",
    "src/outcomeaware/experiments/endpoint_posterior.py",
)


def expected_walk_length(bg, start: int) -> float:
    """E[steps to absorption] by one backward pass over the fitness DAG."""
    order = fitness_order(bg)                       # increasing fitness
    exp = np.zeros(bg.n_nodes)
    for u in reversed(order):                       # highest fitness first
        if bg.is_absorbing[u]:
            continue
        lo, hi = bg.indptr[u], bg.indptr[u + 1]
        p = bg.probs[lo:hi]
        exp[u] = 1.0 + float(np.dot(p, exp[bg.indices[lo:hi]]))
    return float(exp[start])


def select_starts(bench, rule) -> list[dict]:
    """Deterministic selection: nearest eligible genotype to each target."""
    bg = build_beneficial_graph(bench.graph, bench.fitness, rule)
    order = fitness_order(bg)
    n = bench.n_nodes
    ranks = np.empty(n)
    ranks[np.argsort(bench.fitness, kind="stable")] = np.arange(n)
    pct = 100.0 * ranks / (n - 1)

    eligible = []
    for u in range(n):
        if bg.is_absorbing[u]:
            continue
        dist = endpoint_distribution(bg, u, order=order)
        if len(dist) < MIN_ENDPOINTS:
            continue
        probs = np.array(list(dist.values()))
        h = entropy({k: v for k, v in dist.items()})
        if h < MIN_ENTROPY_NATS:
            continue
        eligible.append({
            "node": u, "sequence": str(bench.sequences[u]),
            "fitness": float(bench.fitness[u]),
            "fitness_percentile": float(pct[u]),
            "n_reachable_endpoints": int(len(dist)),
            "endpoint_entropy_nats": float(h),
            "dominant_endpoint_probability": float(probs.max()),
            "dominant_endpoint_node": int(max(dist, key=dist.get)),
            "expected_walk_length": expected_walk_length(bg, u),
        })

    chosen = []
    for target in TARGET_PERCENTILES:
        pool = [e for e in eligible if e["node"] not in {c["node"] for c in chosen}]
        best = min(pool, key=lambda e: (abs(e["fitness_percentile"] - target),
                                        e["node"]))
        best = dict(best, target_percentile=target)
        chosen.append(best)
    return chosen, len(eligible), int(bg.is_absorbing.sum())


def profile(bench, rule, start: int, budget: int) -> dict:
    """One fit, one evaluation, one acquisition round per method."""
    from outcomeaware.acquisition.methods import (
        AcquisitionState, build_method, needs_edges, needs_execution_paths,
        needs_posterior_sample, needs_traffic,
    )
    from outcomeaware.acquisition.bax import (
        psbax_endpoint_support, sample_execution_paths, walk_execution_path,
    )
    from outcomeaware.acquisition.engine import _edge_state
    from outcomeaware.experiments.trial import directed_edges

    cfgm = yaml.safe_load((ROOT / "configs/phase3b_accelerated.yaml").read_text())["model"]
    idx = bench.sample_indices(budget, seed=909_101)
    obs = bench.reveal(idx, noise_mode="deposited")
    t0 = time.perf_counter()
    model = fit_frozen_model(bench, obs, cfgm["name"], cfgm, "coherent_uninflated")
    t_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    land = model.sample_joint(bench.sequences, N_EVAL, seed=1)
    posterior_endpoints(land, bench.graph, start, rule)
    t_eval = time.perf_counter() - t0

    src, dst = directed_edges(bench.graph)
    cands = np.setdiff1d(np.arange(bench.n_nodes), idx)
    phi_c = model.base.encoder.transform(bench.sequences[cands])
    dphi = (model.base.encoder.transform(bench.sequences[dst])
            - model.base.encoder.transform(bench.sequences[src]))
    t0 = time.perf_counter()
    tl = model.sample_joint(bench.sequences, N_TRAFFIC, seed=2)
    _, traffic = posterior_endpoints(tl, bench.graph, start, rule,
                                     with_traffic=True)
    t_traffic = time.perf_counter() - t0
    active = np.flatnonzero(traffic > 1e-9)
    em, evv, ee = _edge_state(model, dphi, active, src.size)

    per_method = {}
    for m in METHODS:
        extras: dict = {}
        t0 = time.perf_counter()
        if needs_execution_paths(m):
            paths = sample_execution_paths(model, bench, start, rule, N_PATHS,
                                           seed=3)
            extras["phi_paths"] = [
                model.base.encoder.transform(bench.sequences[p["queried"]])
                for p in paths]
        if needs_posterior_sample(m):
            draw = model.sample_joint(bench.sequences, 1, seed=4)[0]
            if m == "psbax":
                extras["psbax_target"] = psbax_endpoint_support(
                    bench, draw, start, rule)
            else:
                bgd = build_beneficial_graph(bench.graph, draw, rule)
                extras["psbax_path_target"] = walk_execution_path(
                    bench.graph, bgd, start, np.random.default_rng(5))["queried"]
        if m == "permuted_traffic":
            extras["traffic_permutation"] = np.random.default_rng(6).permutation(
                src.size)
        if m == "frozen_traffic":
            extras["frozen_traffic"] = traffic
        t_prep = time.perf_counter() - t0
        if needs_traffic(m):
            t_prep += t_traffic
        st = AcquisitionState(
            base=model.base, inflation=model.inflation,
            sequences=bench.sequences, candidates=cands, phi_cand=phi_c,
            obs_var_cand=np.full(cands.size, float(np.mean(obs.variances))),
            dphi=dphi if needs_edges(m) else dphi,
            edge_mean=em, edge_var=evv, edge_entropy=ee, traffic=traffic,
            rng=np.random.default_rng(7), extras=extras)
        t0 = time.perf_counter()
        build_method(m)(st)
        per_method[m] = float(time.perf_counter() - t0 + t_prep)
    return {"fit_seconds": t_fit, "eval_seconds": t_eval,
            "acquisition_seconds_per_round": per_method,
            "n_candidates": int(cands.size), "n_directed_edges": int(src.size)}


def main() -> int:
    base_cfg = yaml.safe_load(
        (ROOT / "configs/phase3b_accelerated.yaml").read_text())
    ev = base_cfg["evolution"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))
    bench = load_benchmark(SLICE, ROOT / base_cfg["benchmark"]["processed_dir"])
    budget = int(round(bench.n_nodes * BUDGET_FRACTION))

    starts, n_eligible, n_absorbing = select_starts(bench, rule)
    print(f"GB1 {SLICE}: {bench.n_nodes} genotypes, {n_absorbing} local optima, "
          f"{n_eligible} eligible starts, budget {budget} ({BUDGET_FRACTION:.1%})\n")
    print("SELECTED STARTING GENOTYPES")
    print(f"  {'target':>7s} {'seq':6s} {'node':>5s} {'pct':>6s} {'ends':>5s} "
          f"{'H(nats)':>8s} {'P(dom)':>7s} {'E[len]':>7s}")
    for s in starts:
        print(f"  {s['target_percentile']:7.0f} {s['sequence']:6s} "
              f"{s['node']:5d} {s['fitness_percentile']:6.2f} "
              f"{s['n_reachable_endpoints']:5d} {s['endpoint_entropy_nats']:8.4f} "
              f"{s['dominant_endpoint_probability']:7.4f} "
              f"{s['expected_walk_length']:7.3f}")

    print("\nPROFILING (1 BLAS thread, development seed 909101)")
    prof = profile(bench, rule, starts[1]["node"], budget)
    print(f"  fit {prof['fit_seconds']:.2f}s   evaluation @{N_EVAL} "
          f"{prof['eval_seconds']:.3f}s   {prof['n_candidates']} candidates, "
          f"{prof['n_directed_edges']} edges")
    for m, t in prof["acquisition_seconds_per_round"].items():
        print(f"    {m:20s} {t:.4f} s/round")

    # ---- runtime estimate --------------------------------------------------
    n_rounds, n_seeds, n_starts = 10, 5, 3
    per_arm = {m: prof["fit_seconds"] / len(METHODS)        # cache amortised
               + (n_rounds + 1) * prof["eval_seconds"]
               + n_rounds * t
               for m, t in prof["acquisition_seconds_per_round"].items()}
    per_seed = sum(per_arm.values())
    est = {
        "per_arm_seconds": per_arm,
        "per_paired_seed_seconds": per_seed,
        "per_start_genotype_seconds": per_seed * n_seeds,
        "total_seconds": per_seed * n_seeds * n_starts,
        "total_minutes": per_seed * n_seeds * n_starts / 60.0,
        "n_arms": len(METHODS) * n_seeds * n_starts,
        "n_acquisitions": len(METHODS) * n_seeds * n_starts * n_rounds,
    }
    print(f"\nRUNTIME ESTIMATE")
    print(f"  per paired seed (6 arms) {per_seed:6.1f} s")
    print(f"  per starting genotype    {est['per_start_genotype_seconds']:6.1f} s")
    print(f"  total ({est['n_arms']} arms, {est['n_acquisitions']} acquisitions) "
          f"{est['total_minutes']:.1f} min")
    within = est["total_minutes"] <= 30.0
    print(f"  within the 30-minute target: {within}")
    batch = max(1, int(13 * 60 // max(per_seed, 1e-9)))
    print(f"  seeds that fit in a 13-minute batch: {batch}")

    # ---- write config ------------------------------------------------------
    cfg = {
        "config_version": 1,
        "status": "frozen_not_launched",
        "study_type": "supplementary within-protein robustness study; NOT an "
                      "independent cross-protein confirmation",
        "benchmark": {"slice": SLICE,
                      "processed_dir": base_cfg["benchmark"]["processed_dir"]},
        "evolution": base_cfg["evolution"],
        "model": base_cfg["model"],
        "posterior": {"mode": "coherent_uninflated", "candidate_noise": "common"},
        "acquisition": {"budget": budget, "n_rounds": n_rounds,
                        "n_eval_samples": N_EVAL,
                        "n_traffic_samples": N_TRAFFIC,
                        "n_execution_paths": N_PATHS},
        "methods": {"primary": "path_relevance",
                    "comparators": ["infobax", "psbax_path", "max_variance",
                                    "random"],
                    "controls": ["permuted_traffic"]},
        "starts": starts,
        "start_selection": {
            "target_percentiles": list(TARGET_PERCENTILES),
            "eligibility": {"non_absorbing": True,
                            "min_reachable_endpoints": MIN_ENDPOINTS,
                            "min_endpoint_entropy_nats": MIN_ENTROPY_NATS},
            "rule": "nearest eligible genotype to each target fitness "
                    "percentile; ties break to the lowest node index",
            "n_eligible": n_eligible,
            "caveat": "Eligibility uses ground-truth landscape structure, so "
                      "the three starts are deliberately nontrivial "
                      "evolutionary prediction problems, not a random sample "
                      "of starting genotypes. Ground truth is used only to "
                      "construct and score the benchmark and is never visible "
                      "to any acquisition method.",
        },
        "seeds": {"seed_base": 61000, "n_seeds_per_start": n_seeds,
                  "schedule": {s["sequence"]: list(range(61000 + 100 * i,
                                                         61000 + 100 * i + n_seeds))
                               for i, s in enumerate(starts)}},
        "statistics": {
            "primary_metric": "normalised trapezoidal AUC of endpoint "
                              "Jensen-Shannon DIVERGENCE (nats), rounds 0-10",
            "report_per_start": True,
            "aggregate": "paired differences weighted equally across the "
                         "three starting conditions",
            "comparator_definitions": "identical to the primary benchmark",
            "independence": "the three starting conditions are NOT independent "
                            "biological datasets and must not be pooled as such",
            "preserve_unfavourable_results": True,
        },
        "runtime_estimate": est,
        "random_seed": 20261206,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "configs/phase3b_robust.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))

    # ---- freeze record (timestamp preserved on re-invocation) --------------
    rec_path = OUT / "frozen_protocol.json"
    hashes = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]
              for rel in HASHED if (ROOT / rel).exists()}
    if rec_path.exists():
        prev = json.loads(rec_path.read_text())
        frozen_at = prev["frozen_at"]
        note = ("timestamp preserved from the original freeze; "
                "re-invocation does not overwrite it")
    else:
        frozen_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        note = "original freeze"
    rec_path.write_text(json.dumps(
        {"frozen_at": frozen_at, "frozen_at_note": note,
         "config_path": "configs/phase3b_robust.yaml", "config": cfg,
         "source_hashes_sha256_16": hashes}, indent=2, sort_keys=True,
        default=str))
    print(f"\nFROZEN PROTOCOL  {rec_path.relative_to(ROOT)}  ({note})")
    for k, v in sorted(hashes.items()):
        print(f"  {v}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
