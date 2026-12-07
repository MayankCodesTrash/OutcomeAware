#!/usr/bin/env python3
"""Accelerated competitive benchmark, batched execution."""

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

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from outcomeaware.acquisition.engine import (  # noqa: E402
    SequentialConfig,
    reference_distribution,
    run_sequential,
)
from outcomeaware.evolution.endpoints import entropy  # noqa: E402
from outcomeaware.evolution.transitions import TransitionModel  # noqa: E402
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402

HASHED = (
    "configs/phase3b_accelerated.yaml",
    "src/outcomeaware/acquisition/engine.py",
    "src/outcomeaware/acquisition/methods.py",
    "src/outcomeaware/acquisition/scoring.py",
    "src/outcomeaware/acquisition/bax.py",
    "src/outcomeaware/models/bayeslin.py",
    "src/outcomeaware/evolution/endpoints.py",
    "src/outcomeaware/evolution/transitions.py",
    "src/outcomeaware/experiments/endpoint_posterior.py",
)


def freeze_hashes() -> dict:
    out = {}
    for rel in HASHED:
        out[rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path,
                    default=ROOT / "configs/phase3b_accelerated.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase3b_accel")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ev, aq = cfg["evolution"], cfg["acquisition"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))
    methods = [cfg["methods"]["primary"], *cfg["methods"]["comparators"],
               *cfg["methods"]["controls"]]

    bench = load_benchmark(cfg["benchmark"]["slice"],
                           ROOT / cfg["benchmark"]["processed_dir"])
    start = int(bench.starts[cfg["benchmark"]["start"]]["node"])
    ref = reference_distribution(bench, rule, start)
    bench.reset_evaluation_log()

    cache = args.out / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    hashes = freeze_hashes()
    (args.out / "frozen_protocol.json").write_text(json.dumps(
        {"config_path": str(args.config.relative_to(ROOT)), "config": cfg,
         "source_hashes_sha256_16": hashes,
         "methods_executed_in_order": methods,
         "metric": "Jensen-Shannon DIVERGENCE in nats (not JS distance); "
                   "normalised trapezoidal AUC over rounds 0-10",
         "reference_entropy_nats": entropy(ref),
         "n_genotypes": int(bench.n_nodes),
         "start_sequence": bench.starts[cfg["benchmark"]["start"]]["sequence"],
         "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        indent=2, sort_keys=True, default=str))

    print("FROZEN PROTOCOL")
    for k, v in hashes.items():
        print(f"  {v}  {k}")
    print(f"\n  {bench.n_nodes} genotypes, start "
          f"{bench.starts[cfg['benchmark']['start']]['sequence']}, "
          f"reference entropy {entropy(ref):.4f} nats")
    print(f"  traffic {aq['n_traffic_samples']}, eval {aq['n_eval_samples']}, "
          f"paths {aq['n_execution_paths']}, rounds {aq['n_rounds']}")
    print(f"  seeds {args.seeds}\n", flush=True)

    runs, checks, t0 = [], [], time.time()
    for seed in args.seeds:
        obs_ref = None
        round0 = {}
        for method in methods:
            arm = cache / f"{method}_s{seed}_r{aq['n_rounds']}.json"
            if arm.exists():
                r = json.loads(arm.read_text())
            else:
                sc = SequentialConfig(
                    budget=aq["budget"], n_rounds=aq["n_rounds"], seed=seed,
                    method=method, model_name=cfg["model"]["name"],
                    n_eval_samples=aq["n_eval_samples"],
                    n_traffic_samples=aq["n_traffic_samples"],
                    n_execution_paths=aq["n_execution_paths"],
                    candidate_noise=cfg["posterior"]["candidate_noise"],
                    posterior_mode=cfg["posterior"]["mode"],
                )
                r = run_sequential(bench, sc, cfg["model"], rule, start, ref)
                arm.write_text(json.dumps(r, indent=2, sort_keys=True,
                                          default=str))
            runs.append(r)

            # ---- per-arm correctness checks --------------------------------
            js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
            nodes = [p["node"] for p in r["picks"]]
            obs_now = tuple(sorted(map(int, bench.sample_indices(
                aq["budget"], seed=seed))))
            if obs_ref is None:
                obs_ref = obs_now
            round0[method] = r["history"][0]["jensen_shannon_nats"]
            checks.append({
                "seed": seed, "method": method,
                "identical_initial_observations": obs_now == obs_ref,
                "identical_round0_evaluation":
                    abs(round0[method] - round0[methods[0]]) < 1e-12,
                "posterior_mode_ok": r["posterior_mode"] == "coherent_uninflated",
                "inflation_is_one": r["inflation"] == 1.0,
                "candidate_noise_ok": r["candidate_noise"] == "common",
                "no_repeated_measurements": len(set(nodes)) == len(nodes),
                "one_new_per_round": [h["n_observed"] for h in r["history"]]
                    == list(range(aq["budget"], aq["budget"] + aq["n_rounds"] + 1)),
                "finite_metrics": bool(np.isfinite(js).all()),
                # random has no acquisition score (stored as NaN by design)
                "finite_scores": method == "random" or all(
                    np.isfinite(float(p["score"])) for p in r["picks"] if "score" in p),
                "valid_endpoint_distribution":
                    abs(r["history"][-1].get("posterior_mass_total", 1.0) - 1.0) < 1e-6,
            })
            print(f"  s={seed} {method:33s} JS {r['js_initial']:.4f}->"
                  f"{r['js_final']:.4f} auc={r['auc_js']:.4f} "
                  f"acq={r['timing']['acquisition_seconds_total']:.1f}s "
                  f"wall={r['timing'].get('wall_seconds', float('nan')):.0f}s",
                  flush=True)

    bad = [c for c in checks if not all(v is True for k, v in c.items()
                                        if k not in ("seed", "method"))]
    out = {"frozen_protocol": str((args.out / "frozen_protocol.json")
                                  .relative_to(ROOT)),
           "seeds": list(args.seeds), "methods": methods,
           "n_arms": len(runs), "runs": runs, "checks": checks,
           "failed_checks": bad, "total_seconds": time.time() - t0,
           "note": "No significance testing performed. Analysis deferred "
                   "until all batches complete."}
    (args.out / f"batch_{min(args.seeds)}_{max(args.seeds)}.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, default=str))

    print(f"\n{len(runs)} arms, {len(bad)} failed correctness checks, "
          f"{time.time()-t0:.0f}s")
    if bad:
        print("FAILURES:")
        for c in bad[:10]:
            print("  ", {k: v for k, v in c.items() if v is not True})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
