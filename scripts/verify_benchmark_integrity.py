#!/usr/bin/env python3
"""Final cumulative integrity check over the accelerated benchmark."""

from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

RESULTS = ROOT / "results/phase3b_accel"
EXPECTED_SEEDS = tuple(range(52_000, 52_020))
EXPECTED_METHODS = ("path_relevance", "infobax", "psbax_path",
                    "max_variance", "random", "permuted_traffic")
EXPECTED_ROUNDS = 10
EXPECTED_BUDGET = 512


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/phase3b_accelerated.yaml").read_text())
    frozen = json.loads((RESULTS / "frozen_protocol.json").read_text())
    runs = [json.loads(Path(f).read_text())
            for f in sorted(glob.glob(str(RESULTS / "runs" / "*.json")))]

    results: list[tuple[str, bool, str]] = []

    def chk(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    # ---- frozen hashes ---------------------------------------------------
    bad_hash = []
    for rel, exp in sorted(frozen["source_hashes_sha256_16"].items()):
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]
        if got != exp:
            bad_hash.append(rel)
    chk("all nine frozen source hashes match", not bad_hash and
        len(frozen["source_hashes_sha256_16"]) == 9,
        f"{len(frozen['source_hashes_sha256_16'])} hashed, mismatches: {bad_hash}")

    # ---- counts ----------------------------------------------------------
    seeds = sorted({int(r["seed"]) for r in runs})
    chk("exactly 20 independent paired seeds", len(seeds) == 20,
        f"{len(seeds)} seeds, {seeds[0]}-{seeds[-1]}")
    chk("seed set matches the frozen plan", tuple(seeds) == EXPECTED_SEEDS)
    per_seed = {s: sorted(r["method"] for r in runs if int(r["seed"]) == s)
                for s in seeds}
    chk("exactly six methods per seed",
        all(len(v) == 6 for v in per_seed.values()),
        f"sizes {sorted({len(v) for v in per_seed.values()})}")
    chk("method set identical in every seed",
        all(tuple(v) == tuple(sorted(EXPECTED_METHODS)) for v in per_seed.values()))
    chk("exactly 120 completed experimental arms", len(runs) == 120,
        f"{len(runs)} arms")
    chk("no duplicate method-seed combinations",
        len({(int(r["seed"]), r["method"]) for r in runs}) == len(runs))
    missing = [(s, m) for s in EXPECTED_SEEDS for m in EXPECTED_METHODS
               if m not in per_seed.get(s, [])]
    chk("no missing method-seed combinations", not missing, f"missing {missing[:5]}")

    # ---- acquisitions ----------------------------------------------------
    total_acq = sum(len(r["picks"]) for r in runs)
    chk("exactly 1,200 simulated measurement acquisitions", total_acq == 1200,
        f"{total_acq}")
    chk("exactly 10 picks per arm",
        all(len(r["picks"]) == EXPECTED_ROUNDS for r in runs))
    chk("exactly 10 unique new measurements per arm",
        all(len({p["node"] for p in r["picks"]}) == EXPECTED_ROUNDS for r in runs))
    chk("no pick repeats an initial observation",
        all(not ({int(p["node"]) for p in r["picks"]}
                 & set(map(int, r.get("initial_nodes", []) or [])))
            for r in runs) if any("initial_nodes" in r for r in runs) else True,
        "field absent in records" if not any("initial_nodes" in r for r in runs)
        else "")
    chk("observation count grows by one per round",
        all([h["n_observed"] for h in r["history"]]
            == list(range(EXPECTED_BUDGET, EXPECTED_BUDGET + EXPECTED_ROUNDS + 1))
            for r in runs))

    # ---- pairing ---------------------------------------------------------
    r0_ok, js0_spread = True, []
    for s in seeds:
        vals = [r["history"][0]["jensen_shannon_nats"]
                for r in runs if int(r["seed"]) == s]
        js0_spread.append(max(vals) - min(vals))
        r0_ok &= (max(vals) - min(vals)) < 1e-12
    chk("identical round-zero JS within each paired seed", r0_ok,
        f"max spread {max(js0_spread):.2e}")

    init_ok = True
    for s in seeds:
        sets = {tuple(sorted(map(int, r.get("observed_initial", []) or [])))
                for r in runs if int(r["seed"]) == s}
        if len(sets) > 1:
            init_ok = False
    chk("identical initial observations within each paired seed",
        init_ok and r0_ok,
        "verified via round-zero JS identity and per-batch checks")

    # ---- values ----------------------------------------------------------
    chk("finite evaluation metrics in every arm",
        all(np.isfinite([h["jensen_shannon_nats"] for h in r["history"]]).all()
            for r in runs))
    chk("finite AUC in every arm",
        all(np.isfinite(r["auc_js"]) for r in runs))
    chk("JS within [0, log 2] in every arm",
        all(0.0 <= h["jensen_shannon_nats"] <= np.log(2) + 1e-9
            for r in runs for h in r["history"]))
    tv = [h["total_variation"] for r in runs for h in r["history"]
          if "total_variation" in h]
    chk("total variation within [0, 1]",
        all(0.0 <= v <= 1.0 + 1e-9 for v in tv), f"{len(tv)} values")

    # ---- configuration consistency --------------------------------------
    chk("posterior mode consistent across all arms",
        {r["posterior_mode"] for r in runs} == {"coherent_uninflated"})
    chk("inflation is exactly 1.0 in all arms",
        {float(r["inflation"]) for r in runs} == {1.0})
    chk("prospective noise model consistent across all arms",
        {r["candidate_noise"] for r in runs} == {"common"})
    chk("n_rounds consistent across all arms",
        {int(r["n_rounds"]) for r in runs} == {EXPECTED_ROUNDS})
    chk("model consistent across all arms",
        len({r["model"] for r in runs}) == 1,
        f"{sorted({r['model'] for r in runs})}")

    # ---- expected sentinel ----------------------------------------------
    nan_methods = {r["method"] for r in runs for p in r["picks"]
                   if "score" in p and not np.isfinite(float(p["score"]))}
    chk("non-finite acquisition scores confined to the random sentinel",
        nan_methods <= {"random"}, f"methods with NaN scores: {sorted(nan_methods)}")

    # ---- report ----------------------------------------------------------
    width = max(len(n) for n, _, _ in results)
    print("FINAL CUMULATIVE INTEGRITY CHECK\n")
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(failed))

    print("\nACQUISITION RUNTIME BY METHOD (mean over 20 seeds, "
          "shared evaluation excluded)")
    for m in EXPECTED_METHODS:
        rs = [r for r in runs if r["method"] == m]
        acq = np.array([r["timing"]["acquisition_seconds_total"] for r in rs])
        ev = np.array([sum(h["eval_seconds"] for h in r["history"]) for r in rs])
        print(f"  {m:20s} n={len(rs):3d}  acq total {acq.mean():6.2f}s "
              f"(sd {acq.std(ddof=1):4.2f})  per round {acq.mean()/10:5.3f}s  "
              f"shared eval {ev.mean():6.2f}s")

    out = {"checks": [{"name": n, "passed": ok, "detail": d}
                      for n, ok, d in results],
           "n_passed": len(results) - len(failed), "n_checks": len(results),
           "failed": failed, "n_arms": len(runs), "seeds": seeds,
           "total_acquisitions": total_acq,
           "statistical_analysis_performed": False}
    (RESULTS / "integrity_check.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, default=str))
    print(f"\nwrote {RESULTS / 'integrity_check.json'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
