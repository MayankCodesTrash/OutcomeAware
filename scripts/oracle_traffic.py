#!/usr/bin/env python3
"""oracle-traffic diagnostic."""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from outcomeaware.acquisition import engine as _engine  # noqa: E402
from outcomeaware.acquisition import methods as _methods  # noqa: E402
from outcomeaware.acquisition.engine import (  # noqa: E402
    SequentialConfig, reference_distribution, run_sequential)
from outcomeaware.acquisition.methods import _argmax_stable  # noqa: E402
from outcomeaware.acquisition.scoring import (  # noqa: E402
    moment_matrix, score_candidates)
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution_and_traffic, fitness_order)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel, build_beneficial_graph)
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402
from outcomeaware.experiments.trial import directed_edges  # noqa: E402

from run_phase3b_matched import nested_indices  # noqa: E402

OUT = ROOT / "results/phase3b_oracle_traffic"
METHOD = "oracle_traffic"
_ORACLE: dict[int, np.ndarray] = {}      # start node -> reference traffic


def reference_traffic(bench, rule, start: int) -> np.ndarray:
    """True edge traversal probabilities on the complete measured landscape."""
    src, dst = directed_edges(bench.graph)
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    bg = build_beneficial_graph(bench.graph, bench.fitness, rule)
    _, tr = endpoint_distribution_and_traffic(bg, int(start),
                                              order=fitness_order(bg))
    out = np.zeros(src.size)
    s = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
    for a, b, t in zip(s, bg.indices, tr):
        out[slot[(int(a), int(b))]] += t
    return out


def select_oracle_traffic(st):
    """OutcomeAware-Path scoring with reference traffic weights."""
    omega = _ORACLE[int(st.extras["oracle_start"])] if "oracle_start" in st.extras \
        else _ORACLE[next(iter(_ORACLE))]
    scores = score_candidates(st.base, st.phi_cand,
                              moment_matrix(st.dphi, omega), st.obs_var_cand)
    pos = _argmax_stable(scores)
    return pos, {"score": float(scores[pos]),
                 "score_median": float(np.median(scores)),
                 "weighting": "oracle_reference_traffic",
                 "n_active_edges": int((omega > 1e-9).sum())}


def install():
    """Register the method without editing any frozen source file."""
    _methods._DISPATCH[METHOD] = select_oracle_traffic
    base_edges, base_traffic = _methods.needs_edges, _methods.needs_traffic
    _engine.needs_edges = lambda m: True if m == METHOD else base_edges(m)
    _engine.needs_traffic = lambda m: False if m == METHOD else base_traffic(m)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k8", action="store_true",
                    help="also run the 20 k8 seeds at budget 512")
    args = ap.parse_args()
    install()

    rob = yaml.safe_load((ROOT / "configs/phase3b_robust.yaml").read_text())
    acc = yaml.safe_load((ROOT / "configs/phase3b_accelerated.yaml").read_text())
    ev = rob["evolution"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "runs"
    cache.mkdir(parents=True, exist_ok=True)

    rec = OUT / "frozen_protocol.json"
    hashed = ("scripts/oracle_traffic.py", "configs/phase3b_robust.yaml",
              "configs/phase3b_matched_budget.yaml",
              "src/outcomeaware/acquisition/engine.py",
              "src/outcomeaware/acquisition/methods.py",
              "src/outcomeaware/acquisition/scoring.py")
    if not rec.exists():
        rec.write_text(json.dumps({
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "study_type": "privileged-information diagnostic; NOT deployable, "
                          "NOT a confirmatory benchmark",
            "intervention": "posterior-estimated traffic replaced by reference "
                            "edge traversal probabilities from the complete "
                            "measured landscape; fixed for the whole arm",
            "source_hashes_sha256_16": {
                h: hashlib.sha256((ROOT / h).read_bytes()).hexdigest()[:16]
                for h in hashed},
        }, indent=2, sort_keys=True))
        print("frozen diagnostic protocol written")

    jobs = []
    k6 = load_benchmark("alphabet_k6", ROOT / "data/processed")
    for spec in rob["starts"]:
        for budget in (162, 271):
            jobs.append(("k6", k6, spec["sequence"], int(spec["node"]),
                         budget, rob["seeds"]["schedule"][spec["sequence"]],
                         rob["model"], rob["acquisition"]))
    if args.k8:
        k8 = load_benchmark("alphabet_k8", ROOT / "data/processed")
        s8 = acc["benchmark"]["start"]
        jobs.append(("k8", k8, "RFCV", int(k8.starts[s8]["node"]), 512,
                     list(range(52_000, 52_020)), acc["model"],
                     acc["acquisition"]))

    runs, checks, t0 = [], [], time.time()
    for land, bench, tag, start, budget, seeds, model_cfg, aq in jobs:
        _ORACLE.clear()
        _ORACLE[start] = reference_traffic(bench, rule, start)
        ref = reference_distribution(bench, rule, start)

        wrapped = bench
        if budget == 271:
            from run_phase3b_matched import NestedBenchmark
            table = {int(s): nested_indices(bench, int(s)) for s in seeds}
            wrapped = NestedBenchmark(bench, table)
        wrapped.reset_evaluation_log()
        print(f"\n{land} {tag} budget {budget}: "
              f"{int((_ORACLE[start] > 0).sum())} edges carry reference "
              f"traffic, total mass {_ORACLE[start].sum():.3f}", flush=True)

        for seed in seeds:
            arm = cache / f"{land}_{tag}_b{budget}_s{seed}.json"
            if arm.exists():
                r = json.loads(arm.read_text())
            else:
                sc = SequentialConfig(
                    budget=budget, n_rounds=aq["n_rounds"], seed=seed,
                    method=METHOD, model_name=model_cfg["name"],
                    n_eval_samples=aq["n_eval_samples"],
                    n_traffic_samples=aq["n_traffic_samples"],
                    n_execution_paths=aq["n_execution_paths"],
                    candidate_noise="common",
                    posterior_mode="coherent_uninflated")
                r = run_sequential(wrapped, sc, model_cfg, rule, start, ref)
                r.update({"landscape": land, "start_sequence": tag,
                          "start_node": start, "oracle_traffic": True})
                arm.write_text(json.dumps(r, indent=2, sort_keys=True,
                                          default=str))
            runs.append(r)
            js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
            nodes = [p["node"] for p in r["picks"]]
            checks.append({
                "landscape": land, "start": tag, "budget": budget,
                "seed": int(seed),
                "ten_unique_picks": len(set(nodes)) == 10,
                "one_new_per_round": [h["n_observed"] for h in r["history"]]
                    == list(range(budget, budget + aq["n_rounds"] + 1)),
                "finite_metrics": bool(np.isfinite(js).all()),
                "posterior_mode_ok": r["posterior_mode"] == "coherent_uninflated",
                "candidate_noise_ok": r["candidate_noise"] == "common",
                "inflation_is_one": r["inflation"] == 1.0,
            })
            print(f"  {tag} b={budget} s={seed} JS {r['js_initial']:.4f}->"
                  f"{r['js_final']:.4f} auc={r['auc_js']:.4f} "
                  f"acq={r['timing']['acquisition_seconds_total']:.1f}s",
                  flush=True)

    bad = [c for c in checks if not all(
        v is True for k, v in c.items()
        if k not in ("landscape", "start", "budget", "seed"))]
    (OUT / "batch.json").write_text(json.dumps(
        {"n_arms": len(runs), "runs": runs, "checks": checks,
         "failed_checks": bad, "total_seconds": time.time() - t0},
        indent=2, sort_keys=True, default=str))
    print(f"\n{len(runs)} oracle arms, {len(bad)} failed checks, "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
