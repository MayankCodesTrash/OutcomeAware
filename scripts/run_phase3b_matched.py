#!/usr/bin/env python3
"""matched information-budget intervention (k6, budget 162 -> 271)."""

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
from outcomeaware.evolution.transitions import TransitionModel  # noqa: E402
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402

OUT = ROOT / "results/phase3b_matched_budget"
OLD_BUDGET = 162
NEW_BUDGET = 271
HASHED = ("configs/phase3b_matched_budget.yaml",
          "scripts/run_phase3b_matched.py",
          "src/outcomeaware/acquisition/engine.py",
          "src/outcomeaware/acquisition/methods.py",
          "src/outcomeaware/acquisition/scoring.py",
          "src/outcomeaware/acquisition/bax.py",
          "src/outcomeaware/models/bayeslin.py",
          "src/outcomeaware/evolution/endpoints.py",
          "src/outcomeaware/evolution/transitions.py",
          "src/outcomeaware/experiments/endpoint_posterior.py")


def nested_indices(bench, seed: int) -> np.ndarray:
    """The original 162 for this seed, plus 109 deterministic additions."""
    base = np.asarray(bench.sample_indices(OLD_BUDGET, seed=seed), dtype=np.int64)
    remaining = np.setdiff1d(np.arange(bench.n_nodes), base)
    rng = np.random.default_rng(900_000 + 31 * int(seed))
    extra = rng.choice(remaining, NEW_BUDGET - base.size, replace=False)
    return np.sort(np.concatenate([base, extra]))


class NestedBenchmark:
    """Read-only wrapper returning a precomputed nested initial design."""

    def __init__(self, inner, table: dict[int, np.ndarray]):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_table", table)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def sample_indices(self, budget, *, seed, include=()):
        table = object.__getattribute__(self, "_table")
        if budget == NEW_BUDGET and int(seed) in table:
            return table[int(seed)].copy()
        return object.__getattribute__(self, "_inner").sample_indices(
            budget, seed=seed, include=include)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-index", type=int, nargs="+",
                    default=[0, 1, 2])
    args = ap.parse_args()

    rob = yaml.safe_load((ROOT / "configs/phase3b_robust.yaml").read_text())
    cfg = json.loads(json.dumps(rob))          # deep copy
    cfg["acquisition"]["budget"] = NEW_BUDGET
    cfg["status"] = "matched_budget_intervention"
    cfg["intervention"] = {
        "type": "matched information budget (post-hoc explanatory)",
        "change": f"initial budget {OLD_BUDGET} -> {NEW_BUDGET}",
        "ratio_k6": NEW_BUDGET / 171, "ratio_k8": 512 / 323,
        "nesting": "original 162 retained as a strict subset; 109 additional "
                   "genotypes drawn deterministically from the remainder",
        "not_a_confirmatory_benchmark": True,
    }
    cfg_path = ROOT / "configs/phase3b_matched_budget.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cfg = yaml.safe_load(cfg_path.read_text())

    ev, aq = cfg["evolution"], cfg["acquisition"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))
    methods = [cfg["methods"]["primary"], *cfg["methods"]["comparators"],
               *cfg["methods"]["controls"]]
    inner = load_benchmark(cfg["benchmark"]["slice"], ROOT / "data/processed")

    all_seeds = sorted({s for v in cfg["seeds"]["schedule"].values() for s in v})
    table = {int(s): nested_indices(inner, int(s)) for s in all_seeds}
    nest_ok = all(set(map(int, inner.sample_indices(OLD_BUDGET, seed=s)))
                  <= set(map(int, table[s])) for s in table)
    bench = NestedBenchmark(inner, table)
    bench.reset_evaluation_log()

    OUT.mkdir(parents=True, exist_ok=True)
    rec = OUT / "frozen_protocol.json"
    hashes = {r: hashlib.sha256((ROOT / r).read_bytes()).hexdigest()[:16]
              for r in HASHED if (ROOT / r).exists()}
    if rec.exists():                            # write once, never overwrite
        frozen = json.loads(rec.read_text())
        print(f"frozen record already present ({frozen['frozen_at']}); "
              "not overwritten")
    else:
        rec.write_text(json.dumps(
            {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "config_path": "configs/phase3b_matched_budget.yaml",
             "config": cfg, "source_hashes_sha256_16": hashes,
             "nested_subset_verified": bool(nest_ok)},
            indent=2, sort_keys=True, default=str))
        print("frozen record written")
    print(f"nested subset verified: {nest_ok}  "
          f"(|base|={OLD_BUDGET}, |new|={NEW_BUDGET})", flush=True)

    cache = OUT / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    runs, checks, t0 = [], [], time.time()
    for si in args.start_index:
        spec = cfg["starts"][si]
        start = int(spec["node"])
        ref = reference_distribution(inner, rule, start)
        seeds = cfg["seeds"]["schedule"][spec["sequence"]]
        print(f"\nSTART {spec['sequence']} node {start} seeds {seeds}",
              flush=True)
        for seed in seeds:
            round0 = {}
            for method in methods:
                arm = cache / f"{spec['sequence']}_{method}_s{seed}_r{aq['n_rounds']}.json"
                if arm.exists():
                    r = json.loads(arm.read_text())
                else:
                    sc = SequentialConfig(
                        budget=NEW_BUDGET, n_rounds=aq["n_rounds"], seed=seed,
                        method=method, model_name=cfg["model"]["name"],
                        n_eval_samples=aq["n_eval_samples"],
                        n_traffic_samples=aq["n_traffic_samples"],
                        n_execution_paths=aq["n_execution_paths"],
                        candidate_noise=cfg["posterior"]["candidate_noise"],
                        posterior_mode=cfg["posterior"]["mode"])
                    r = run_sequential(bench, sc, cfg["model"], rule, start, ref)
                    r["start_sequence"] = spec["sequence"]
                    r["start_node"] = start
                    arm.write_text(json.dumps(r, indent=2, sort_keys=True,
                                              default=str))
                runs.append(r)
                js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
                nodes = [p["node"] for p in r["picks"]]
                round0[method] = r["history"][0]["jensen_shannon_nats"]
                base162 = set(map(int, inner.sample_indices(OLD_BUDGET,
                                                            seed=seed)))
                checks.append({
                    "start": spec["sequence"], "seed": seed, "method": method,
                    "identical_round0":
                        abs(round0[method] - round0[methods[0]]) < 1e-12,
                    "nested_in_original_162":
                        base162 <= set(map(int, table[int(seed)])),
                    "no_pick_already_observed":
                        not (set(map(int, nodes)) & set(map(int, table[int(seed)]))),
                    "ten_unique_picks": len(set(nodes)) == 10,
                    "one_new_per_round": [h["n_observed"] for h in r["history"]]
                        == list(range(NEW_BUDGET, NEW_BUDGET + aq["n_rounds"] + 1)),
                    "finite_metrics": bool(np.isfinite(js).all()),
                    "posterior_mode_ok":
                        r["posterior_mode"] == "coherent_uninflated",
                    "candidate_noise_ok": r["candidate_noise"] == "common",
                    "inflation_is_one": r["inflation"] == 1.0,
                })
                print(f"  {spec['sequence']} s={seed} {method:22s} "
                      f"JS {r['js_initial']:.4f}->{r['js_final']:.4f} "
                      f"auc={r['auc_js']:.4f} "
                      f"acq={r['timing']['acquisition_seconds_total']:.1f}s",
                      flush=True)

    bad = [c for c in checks if not all(
        v is True for k, v in c.items() if k not in ("start", "seed", "method"))]
    (OUT / "batch.json").write_text(json.dumps(
        {"n_arms": len(runs), "runs": runs, "checks": checks,
         "failed_checks": bad, "total_seconds": time.time() - t0,
         "nested_subset_verified": bool(nest_ok)},
        indent=2, sort_keys=True, default=str))
    print(f"\n{len(runs)} arms, {len(bad)} failed checks, "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
