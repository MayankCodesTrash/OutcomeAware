#!/usr/bin/env python3
"""Within-protein robustness benchmark runner (frozen protocol)."""

from __future__ import annotations

import argparse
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path,
                    default=ROOT / "configs/phase3b_robust.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase3b_robust")
    ap.add_argument("--start-index", type=int, nargs="+", required=True,
                    help="indices into the frozen `starts` list (0, 1, 2)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="override the frozen seed schedule (development use)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ev, aq = cfg["evolution"], cfg["acquisition"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))
    methods = [cfg["methods"]["primary"], *cfg["methods"]["comparators"],
               *cfg["methods"]["controls"]]
    bench = load_benchmark(cfg["benchmark"]["slice"],
                           ROOT / cfg["benchmark"]["processed_dir"])
    bench.reset_evaluation_log()

    cache = args.out / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    runs, checks, t0 = [], [], time.time()

    for si in args.start_index:
        spec = cfg["starts"][si]
        start = int(spec["node"])
        seeds = args.seeds or cfg["seeds"]["schedule"][spec["sequence"]]
        ref = reference_distribution(bench, rule, start)
        print(f"\nSTART {spec['sequence']} (node {start}, pct "
              f"{spec['fitness_percentile']:.1f}, {len(ref)} endpoints, "
              f"H={entropy(ref):.4f} nats)  seeds {list(seeds)}", flush=True)

        for seed in seeds:
            round0 = {}
            for method in methods:
                arm = cache / f"{spec['sequence']}_{method}_s{seed}_r{aq['n_rounds']}.json"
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
                    r["start_sequence"] = spec["sequence"]
                    r["start_node"] = start
                    arm.write_text(json.dumps(r, indent=2, sort_keys=True,
                                              default=str))
                runs.append(r)
                js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
                nodes = [p["node"] for p in r["picks"]]
                round0[method] = r["history"][0]["jensen_shannon_nats"]
                checks.append({
                    "start": spec["sequence"], "seed": seed, "method": method,
                    "identical_round0_evaluation":
                        abs(round0[method] - round0[methods[0]]) < 1e-12,
                    "posterior_mode_ok":
                        r["posterior_mode"] == "coherent_uninflated",
                    "inflation_is_one": r["inflation"] == 1.0,
                    "candidate_noise_ok": r["candidate_noise"] == "common",
                    "no_repeated_measurements": len(set(nodes)) == len(nodes),
                    "one_new_per_round": [h["n_observed"] for h in r["history"]]
                        == list(range(aq["budget"],
                                      aq["budget"] + aq["n_rounds"] + 1)),
                    "finite_metrics": bool(np.isfinite(js).all()),
                })
                print(f"  {spec['sequence']} s={seed} {method:22s} "
                      f"JS {r['js_initial']:.4f}->{r['js_final']:.4f} "
                      f"auc={r['auc_js']:.4f} "
                      f"acq={r['timing']['acquisition_seconds_total']:.1f}s",
                      flush=True)

    bad = [c for c in checks
           if not all(v is True for k, v in c.items()
                      if k not in ("start", "seed", "method"))]
    tag = "_".join(str(i) for i in args.start_index)
    (args.out / f"batch_start{tag}.json").write_text(json.dumps(
        {"start_indices": args.start_index, "methods": methods,
         "n_arms": len(runs), "runs": runs, "checks": checks,
         "failed_checks": bad, "total_seconds": time.time() - t0,
         "note": "Supplementary within-protein robustness study. No "
                 "significance testing performed here."},
        indent=2, sort_keys=True, default=str))
    print(f"\n{len(runs)} arms, {len(bad)} failed checks, "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
