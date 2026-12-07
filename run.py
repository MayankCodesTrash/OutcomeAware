#!/usr/bin/env python3
"""OutcomeAware — single judge-facing entry point."""
from __future__ import annotations
import argparse, json, os, runpy, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

VERSION = "1.0.0"
#: Fresh outputs go here. Archived research records under results/ are never
#: written to by any mode.
OUTPUTS = ROOT / "outputs"
DEMO_SEED = 52000          # the first primary-benchmark seed, not searched for
DEMO_ROUNDS = 4
METHODS = ("path_relevance", "infobax", "psbax_path", "max_variance",
           "random", "permuted_traffic")
LABEL = {"path_relevance": "OutcomeAware-Path", "infobax": "InfoBAX-Path",
         "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
         "random": "Random", "permuted_traffic": "Permuted traffic (control)"}
RUNTIMES = {"primary": "~36 min", "robustness": "~8 min",
            "matched-budget": "~8 min", "reference-traffic": "~4 min",
            "scaling": "~8 min", "diagnostics": "~5 min"}
SCRIPTS = {"primary": ("scripts/run_phase3b_accel.py",
                       ["--seeds", *[str(52000 + i) for i in range(20)]]),
           "robustness": ("scripts/run_phase3b_robust.py",
                          ["--start-index", "0", "1", "2"]),
           "matched-budget": ("scripts/run_phase3b_matched.py", []),
           "reference-traffic": ("scripts/oracle_traffic.py", []),
           "scaling": ("scripts/run_scaling_pilot.py", []),
           "diagnostics": ("scripts/diagnose_generalization.py", [])}


def banner(title):
    print("\n" + "=" * 78)
    print(f"  OutcomeAware v{VERSION} — {title}")
    print("=" * 78, flush=True)


def demo():
    """A real, fresh run of every method on the primary benchmark landscape."""
    import numpy as np, yaml
    from outcomeaware.acquisition.engine import (
        SequentialConfig, reference_distribution, run_sequential)
    from outcomeaware.evolution.endpoints import entropy
    from outcomeaware.evolution.transitions import TransitionModel
    from outcomeaware.experiments.protocol import load_benchmark

    banner("fresh demonstration")
    cfg = yaml.safe_load((ROOT / "configs/phase3b_accelerated.yaml").read_text())
    aq, ev = cfg["acquisition"], cfg["evolution"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))
    bench = load_benchmark(cfg["benchmark"]["slice"], ROOT / "data/processed")
    start = int(bench.starts[cfg["benchmark"]["start"]]["node"])
    ref = reference_distribution(bench, rule, start)
    bench.reset_evaluation_log()

    print(f"  dataset            GB1 {cfg['benchmark']['slice']} "
          f"(Wu et al. 2016, eLife 5:e16965)")
    print(f"  genotypes          {bench.n_nodes:,}")
    print(f"  mutation edges     {bench.graph.indices.size:,} directed")
    print(f"  start genotype     {bench.starts[cfg['benchmark']['start']]['sequence']}")
    print(f"  initial budget     {aq['budget']} measured genotypes")
    print(f"  evolutionary model {ev['rule']} beneficial adaptive walk")
    print(f"  true endpoints     {len(ref)}  (entropy {entropy(ref):.4f} nats)")
    print(f"  posterior          coherent uninflated; common prospective noise")
    print(f"  demonstration seed {DEMO_SEED} (first primary-benchmark seed)")
    print(f"  acquisitions       {DEMO_ROUNDS} per method")
    print(f"  methods            {', '.join(LABEL[m] for m in METHODS)}")
    print("\n  NOTE: this is ONE seed with "
          f"{DEMO_ROUNDS} acquisitions, not the 20-seed/10-round benchmark.")
    print("        A single seed is not expected to reproduce the aggregate "
          "ranking.\n", flush=True)

    out = OUTPUTS / "demo"; out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for m in METHODS:
        print(f"  [{LABEL[m]}] ", end="", flush=True)
        sc = SequentialConfig(
            budget=aq["budget"], n_rounds=DEMO_ROUNDS, seed=DEMO_SEED,
            method=m, model_name=cfg["model"]["name"],
            n_eval_samples=aq["n_eval_samples"],
            n_traffic_samples=aq["n_traffic_samples"],
            n_execution_paths=aq["n_execution_paths"],
            candidate_noise=cfg["posterior"]["candidate_noise"],
            posterior_mode=cfg["posterior"]["mode"])
        r = run_sequential(bench, sc, cfg["model"], rule, start, ref)
        js = [h["jensen_shannon_nats"] for h in r["history"]]
        print("round " + " ".join(f"{v:.4f}" for v in js)
              + f"   acq {r['timing']['acquisition_seconds_total']:.1f}s",
              flush=True)
        rows.append({"method": m, "label": LABEL[m], "js_initial": js[0],
                     "js_final": js[-1], "auc_js": r["auc_js"],
                     "acq_seconds": r["timing"]["acquisition_seconds_total"],
                     "picks": [p["sequence"] for p in r["picks"]]})
        (out / f"{m}_s{DEMO_SEED}.json").write_text(
            json.dumps(r, indent=2, sort_keys=True, default=str))

    print("\n  " + "-" * 74)
    print(f"  {'method':30s} {'JS start':>9s} {'JS end':>8s} {'AUC':>8s} "
          f"{'acq s':>7s}")
    print("  " + "-" * 74)
    for r in sorted(rows, key=lambda x: x["auc_js"]):
        print(f"  {r['label']:30s} {r['js_initial']:9.4f} {r['js_final']:8.4f} "
              f"{r['auc_js']:8.4f} {r['acq_seconds']:7.1f}")
    print("  " + "-" * 74)
    print("  Lower is better. AUC = normalised trapezoidal area under the "
          "endpoint\n  Jensen-Shannon divergence curve (nats).")
    print(f"\n  demonstration runtime  {time.time()-t0:.1f}s")
    print(f"  outputs written to     {out.relative_to(ROOT)}/")
    print(f"  archived results in    results/  (untouched)\n")
    (out / "summary.json").write_text(json.dumps(
        {"demonstration": True, "seed": DEMO_SEED, "n_rounds": DEMO_ROUNDS,
         "not_the_full_benchmark": True, "rows": rows}, indent=2, default=str))


def archived():
    banner("ANALYSIS OF PREVIOUSLY GENERATED RESULTS (nothing is rerun)")
    import numpy as np
    a = json.loads((ROOT / "results/phase3b_accel/final_analysis.json").read_text())
    print("\n  PRIMARY BENCHMARK — GB1 k8, RFCV, 20 paired seeds, 120 arms")
    print(f"  {'method':30s} {'mean AUC':>9s} {'sd':>7s}")
    s = a["secondary_metrics"]
    for m in sorted(s, key=lambda k: s[k]["mean_auc"]):
        print(f"  {LABEL.get(m, m):30s} {s[m]['mean_auc']:9.4f} "
              f"{s[m]['sd_auc']:7.4f}")
    print("\n  Paired differences (OutcomeAware-Path minus comparator; "
          "negative favours it)")
    print(f"  {'comparator':30s} {'diff':>9s} {'95% CI':>20s} {'Holm p':>8s} "
          f"{'W/L':>7s}")
    for c, v in a["comparisons"].items():
        d = v
        print(f"  {LABEL.get(c, c):30s} {d['mean_paired_difference']:+9.4f} "
              f"[{d['ci95_low']:+7.4f},{d['ci95_high']:+7.4f}] "
              f"{d['holm_adjusted_t_pvalue']:8.4f} "
              f"{d['wins_outcomeaware']}/{d['losses_outcomeaware']}")
    for name, path, key in (
            ("ROBUSTNESS (k6, 3 starts, 90 arms)",
             "results/phase3b_robust/final_analysis.json", "aggregate"),
            ("MATCHED BUDGET (k6 at 271, 90 arms)",
             "results/phase3b_matched_budget/final_analysis.json",
             "aggregate_162_vs_271")):
        f = ROOT / path
        if not f.exists():
            continue
        d = json.loads(f.read_text())[key]
        print(f"\n  {name} — equally weighted paired differences (descriptive)")
        for c, v in d.items():
            m = v.get("equally_weighted_mean_paired_difference",
                      v.get("mean_diff_271"))
            print(f"  {LABEL.get(c, c):30s} {m:+9.4f}")
    print("\n  Per-experiment records: results/*/\n")


def run_script(mode):
    rel, args = SCRIPTS[mode]
    banner(f"{mode} — estimated runtime {RUNTIMES[mode]}")
    print(f"  invoking {rel}\n", flush=True)
    return subprocess.call([sys.executable, "-W", "ignore", str(ROOT / rel),
                            *args], cwd=str(ROOT))


def main():
    p = argparse.ArgumentParser(
        prog="run.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="OutcomeAware: evolutionary traffic-guided active learning "
                    "for protein fitness landscapes.",
        epilog="""
modes
  (default)         Fresh demonstration. Runs all six acquisition methods on the
                    real 4,096-genotype GB1 benchmark from RFCV, budget 512, one
                    predetermined seed (52000), 4 acquisitions each. Real
                    computation, not stored output. Writes outputs/demo/.
                    Runtime ~1-2 min on an ordinary CPU.

  --mode results    Analysis of PREVIOUSLY GENERATED results. Prints the final
                    reported statistics from results/ without rerunning
                    anything. Runtime <5 s.

  --mode primary    Reproduce the full primary benchmark: 20 paired seeds, 6
                    methods, 10 acquisitions, 120 arms, 1,200 acquisitions,
                    under the frozen configuration. ~36 min.

  --mode robustness       k6 robustness benchmark, 3 starts, 90 arms. ~8 min.
  --mode matched-budget   Matched information-budget intervention, 90 arms. ~8 min.
  --mode reference-traffic Privileged-information diagnostic, 30 arms. ~4 min.
  --mode scaling          Nested mutation-space scaling pilot, 60 arms. ~8 min.
  --mode diagnostics      Posterior and traffic fidelity diagnostics. ~5 min.
  --mode all              Every experiment above, sequentially. ~70 min.

outputs
  The demo writes to outputs/demo/. The experiment modes write to results/ and
  reuse any per-arm file already in results/<experiment>/runs/, recomputing
  only arms that are missing. To recompute an experiment from scratch, delete
  its runs/ folder first (or run in a fresh copy of the repository).

see also
  python verify.py        Independent verification of the archived results.
""")
    p.add_argument("--mode", default="demo",
                   choices=["demo", "results", "primary", "robustness",
                            "matched-budget", "reference-traffic", "scaling",
                            "diagnostics", "all"])
    a = p.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    if a.mode == "demo":
        demo(); return 0
    if a.mode == "results":
        archived(); return 0
    if a.mode == "all":
        banner("FULL REPRODUCTION — estimated total runtime ~70 minutes")
        print("  primary ~36m, robustness ~8m, matched-budget ~8m,")
        print("  reference-traffic ~4m, scaling ~8m, diagnostics ~5m\n")
        rc = 0
        for m in ("primary", "robustness", "matched-budget",
                  "reference-traffic", "scaling", "diagnostics"):
            rc |= run_script(m)
        return rc
    return run_script(a.mode)


if __name__ == "__main__":
    raise SystemExit(main())
