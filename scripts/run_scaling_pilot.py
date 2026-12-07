#!/usr/bin/env python3
"""controlled mutation-space scaling pilot."""

from __future__ import annotations

import hashlib
import itertools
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
    SequentialConfig, reference_distribution, run_sequential)
from outcomeaware.data.graph import build_graph  # noqa: E402
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution, entropy, fitness_order)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel, build_beneficial_graph)
from outcomeaware.experiments.protocol import (  # noqa: E402
    HiddenBenchmark, load_benchmark)
from outcomeaware.models.features import FeatureEncoder  # noqa: E402

OUT = ROOT / "results/phase3b_scaling_pilot"
START = "RFCV"
SIZES = (8, 7, 6, 5, 4)          # decision-relevant conditions first
METHODS = ("path_relevance", "infobax", "psbax_path", "permuted_traffic")
SEEDS = (71_000, 71_001, 71_002)
RATIO = 512 / 323
N_ROUNDS, N_EVAL, N_TRAFFIC, N_PATHS = 10, 256, 64, 20
RULE = TransitionModel(rule="uniform", delta_abs=1e-12, delta_sigma=0.0)


def nested_alphabets(k8):
    """Per position: RFCV's residue first, then the rest alphabetically."""
    out = []
    for pos in range(4):
        res = sorted({s[pos] for s in k8.sequences})
        anchor = START[pos]
        out.append((anchor, *[r for r in res if r != anchor]))
    return out


def build_sub(k8, order, k):
    """Complete sub-landscape on the first k residues per position."""
    res = tuple(tuple(order[p][:k]) for p in range(4))
    seqs = np.array(["".join(c) for c in itertools.product(*res)])
    look = {str(s): i for i, s in enumerate(k8.sequences)}
    idx = np.array([look[s] for s in seqs])
    # Relabel to one common alphabet so the Hamming-1 graph builder applies;
    # adjacency is unaffected by residue names.
    alpha = tuple("ABCDEFGH"[:k])
    mapping = [{r: alpha[i] for i, r in enumerate(res[p])} for p in range(4)]
    rel = np.array(["".join(mapping[p][s[p]] for p in range(4)) for s in seqs])
    g = build_graph(rel, alphabet=alpha, seq_length=4)
    graph = type(g)(sequences=seqs, codes=g.codes, indptr=g.indptr,
                    indices=g.indices,
                    n_possible_neighbours=g.n_possible_neighbours,
                    measured_neighbour_count=g.measured_neighbour_count,
                    seq_length=4, alphabet_size=k)
    node = int(np.flatnonzero(seqs == START)[0])
    bench = HiddenBenchmark(
        name=f"nested_k{k}", sequences=seqs, fitness=k8.fitness[idx],
        fitness_var=k8.fitness_var[idx], graph=graph, residues=res,
        reference_endpoints={}, starts={}, primary_model_label=RULE.label())
    return bench, node, res


def main() -> int:
    k8 = load_benchmark("alphabet_k8", ROOT / "data/processed")
    order = nested_alphabets(k8)
    model_cfg = yaml.safe_load(
        (ROOT / "configs/phase3b_accelerated.yaml").read_text())["model"]

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "runs"; cache.mkdir(parents=True, exist_ok=True)

    conds, prev_seqs = {}, None
    print("LANDSCAPE CONSTRUCTION (nested from the k8 alphabet)")
    for k in sorted(SIZES):
        bench, node, res = build_sub(k8, order, k)
        bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
        dist = endpoint_distribution(bg, node, order=fitness_order(bg))
        d = FeatureEncoder(res, order=2).dimension
        budget = int(round(d * RATIO))
        deg = float(np.mean(np.diff(bench.graph.indptr)))
        exp_len = 0.0
        e = np.zeros(bg.n_nodes)
        for u in reversed(fitness_order(bg)):
            if bg.is_absorbing[u]:
                continue
            lo, hi = bg.indptr[u], bg.indptr[u + 1]
            e[u] = 1.0 + float(np.dot(bg.probs[lo:hi], e[bg.indices[lo:hi]]))
        exp_len = float(e[node])
        rank = float(np.mean(bench.fitness < bench.fitness[node]))
        seqset = set(map(str, bench.sequences))
        nested_ok = prev_seqs is None or prev_seqs <= seqset
        prev_seqs = seqset
        conds[k] = {"k": k, "n_genotypes": int(bench.n_nodes),
                    "n_directed_edges": int(bench.graph.indices.size),
                    "mean_mutational_degree": deg, "feature_dim": d,
                    "budget": budget,
                    "relative_coverage": budget / bench.n_nodes,
                    "n_reachable_endpoints": len(dist),
                    "endpoint_entropy_nats": float(entropy(dist)),
                    "expected_walk_length": exp_len,
                    "start_fitness_percentile": 100 * rank,
                    "nested_in_previous": bool(nested_ok),
                    "start_eligible": len(dist) >= 2}
        c = conds[k]
        print(f"  k{k}: n={c['n_genotypes']:5d} E={c['n_directed_edges']:6d} "
              f"deg={deg:5.1f} d={d:4d} budget={budget:4d} "
              f"cov={c['relative_coverage']:.3f} ends={len(dist)} "
              f"H={c['endpoint_entropy_nats']:.4f} E[len]={exp_len:.2f} "
              f"pct={100*rank:5.1f} nested={nested_ok} "
              f"eligible={c['start_eligible']}", flush=True)

    bad = [k for k, c in conds.items() if not c["start_eligible"]]
    if bad:
        print(f"\nBLOCKER: RFCV has <2 reachable endpoints at k={bad}")
        return 1

    rec = OUT / "frozen_protocol.json"
    if not rec.exists():
        rec.write_text(json.dumps({
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "study_type": "exploratory scaling pilot; NOT confirmatory",
            "start": START, "start_selection_rule":
                "RFCV, present in all constructed landscapes by construction",
            "nesting_rule": "per position, k8 residues ordered with RFCV's "
                            "residue first then alphabetically; size-k "
                            "alphabet = first k",
            "methods": list(METHODS), "seeds": list(SEEDS),
            "n_rounds": N_ROUNDS, "n_eval_samples": N_EVAL,
            "n_traffic_samples": N_TRAFFIC, "n_execution_paths": N_PATHS,
            "information_budget_ratio": RATIO, "conditions": conds,
            "analysis_plan": "descriptive per-landscape means, paired "
                             "differences, W/T/L and per-seed values; no "
                             "confirmatory significance tests at 3 seeds",
            "source_hashes_sha256_16": {
                h: hashlib.sha256((ROOT / h).read_bytes()).hexdigest()[:16]
                for h in ("scripts/run_scaling_pilot.py",
                          "src/outcomeaware/acquisition/engine.py",
                          "src/outcomeaware/acquisition/methods.py",
                          "src/outcomeaware/acquisition/scoring.py")},
        }, indent=2, sort_keys=True, default=str))
        print("\nfrozen protocol written")

    runs, checks, t0 = [], [], time.time()
    for k in SIZES:
        bench, node, _ = build_sub(k8, order, k)
        ref = reference_distribution(bench, RULE, node)
        bench.reset_evaluation_log()
        budget = conds[k]["budget"]
        print(f"\nk{k} (budget {budget})", flush=True)
        for seed in SEEDS:
            r0 = {}
            for m in METHODS:
                arm = cache / f"k{k}_{m}_s{seed}.json"
                if arm.exists():
                    r = json.loads(arm.read_text())
                else:
                    sc = SequentialConfig(
                        budget=budget, n_rounds=N_ROUNDS, seed=seed, method=m,
                        model_name=model_cfg["name"], n_eval_samples=N_EVAL,
                        n_traffic_samples=N_TRAFFIC,
                        n_execution_paths=N_PATHS, candidate_noise="common",
                        posterior_mode="coherent_uninflated")
                    r = run_sequential(bench, sc, model_cfg, RULE, node, ref)
                    r.update({"alphabet_size": k, "start_sequence": START})
                    arm.write_text(json.dumps(r, indent=2, sort_keys=True,
                                              default=str))
                runs.append(r)
                js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
                r0[m] = r["history"][0]["jensen_shannon_nats"]
                checks.append({
                    "k": k, "seed": seed, "method": m,
                    "paired_round0": abs(r0[m] - r0[METHODS[0]]) < 1e-12,
                    "ten_unique_picks":
                        len({p["node"] for p in r["picks"]}) == N_ROUNDS,
                    "finite_metrics": bool(np.isfinite(js).all()),
                    "posterior_ok": r["posterior_mode"] == "coherent_uninflated"
                        and r["inflation"] == 1.0
                        and r["candidate_noise"] == "common"})
                print(f"  k{k} s={seed} {m:20s} JS {r['js_initial']:.4f}->"
                      f"{r['js_final']:.4f} auc={r['auc_js']:.4f} "
                      f"acq={r['timing']['acquisition_seconds_total']:.1f}s",
                      flush=True)
        (OUT / "batch.json").write_text(json.dumps(
            {"n_arms": len(runs), "runs": runs, "checks": checks,
             "conditions": conds, "completed_sizes":
                 sorted({r["alphabet_size"] for r in runs}),
             "total_seconds": time.time() - t0},
            indent=2, sort_keys=True, default=str))

    failed = [c for c in checks if not all(
        v is True for key, v in c.items() if key not in ("k", "seed", "method"))]
    print(f"\n{len(runs)} arms, {len(failed)} failed checks, "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
