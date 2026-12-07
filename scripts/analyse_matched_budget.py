#!/usr/bin/env python3
"""Matched-budget analysis versus the original k6."""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from outcomeaware.acquisition.engine import fit_frozen_model  # noqa: E402
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution_and_traffic, fitness_order, jensen_shannon)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel, build_beneficial_graph)
from outcomeaware.experiments.endpoint_posterior import posterior_endpoints  # noqa: E402
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402
from outcomeaware.experiments.trial import directed_edges  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_phase3b_matched import nested_indices  # noqa: E402

OUT = ROOT / "results/phase3b_matched_budget"
OA = "path_relevance"
COMPS = ("infobax", "psbax_path", "max_variance", "random", "permuted_traffic")
METHODS = (OA, *COMPS)
STARTS = ("PIPG", "QKCH", "KDCT")
LAB = {OA: "OutcomeAware-Path", "infobax": "InfoBAX-Path",
       "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
       "random": "Random", "permuted_traffic": "Permuted traffic"}


def load(d):
    out = {}
    for f in glob.glob(str(d / "runs" / "*.json")):
        r = json.loads(Path(f).read_text())
        out[(r["start_sequence"], int(r["seed"]), r["method"])] = r
    return out


def main() -> int:
    new = load(OUT)
    old = load(ROOT / "results/phase3b_robust")
    cfg = yaml.safe_load((ROOT / "configs/phase3b_matched_budget.yaml").read_text())
    sched = cfg["seeds"]["schedule"]
    ev = cfg["evolution"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))

    def auc(tab, s, m):
        return np.array([tab[(s, sd, m)]["auc_js"] for sd in sched[s]])

    print("PER-START RESULTS AT BUDGET 271")
    per_rows, comp_rows = [], []
    for s in STARTS:
        print(f"\n  {s}")
        print(f"    {'method':24s} {'AUC':>8s} {'sd':>7s} {'finalJS':>8s} "
              f"{'TV':>7s} {'dom':>5s} {'s/rnd':>7s}   {'vs OA: diff':>12s} "
              f"{'W/T/L':>7s}")
        for m in METHODS:
            a = auc(new, s, m)
            rs = [new[(s, sd, m)] for sd in sched[s]]
            fj = float(np.mean([r["history"][-1]["jensen_shannon_nats"] for r in rs]))
            tv = float(np.mean([r["history"][-1]["total_variation"] for r in rs]))
            dom = float(np.mean([r["history"][-1]["top_endpoint_correct"] for r in rs]))
            ac = float(np.mean([r["timing"]["acquisition_seconds_total"] / 10 for r in rs]))
            row = {"start": s, "method": m, "label": LAB[m],
                   "mean_auc": float(a.mean()), "sd_auc": float(a.std(ddof=1)),
                   "mean_final_js": fj, "mean_final_total_variation": tv,
                   "dominant_endpoint_recovery_rate": dom,
                   "mean_acquisition_seconds_per_round": ac}
            per_rows.append(row)
            if m == OA:
                extra = ""
            else:
                d = auc(new, s, OA) - a
                extra = (f"   {d.mean():+12.4f} "
                         f"{int((d<0).sum())}/{int((d==0).sum())}/{int((d>0).sum())}")
                comp_rows.append({"start": s, "comparator": m, "label": LAB[m],
                                  "mean_paired_difference": float(d.mean()),
                                  "median_paired_difference": float(np.median(d)),
                                  "wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
                                  "losses": int((d > 0).sum()),
                                  "relative_auc_reduction":
                                      float((auc(new, s, OA).mean() - a.mean()) / a.mean())})
            print(f"    {LAB[m]:24s} {row['mean_auc']:8.4f} {row['sd_auc']:7.4f} "
                  f"{fj:8.4f} {tv:7.4f} {dom:5.2f} {ac:7.3f}{extra}")

    print("\nAGGREGATE (equal weight across starts; descriptive) "
          "— budget 162 vs 271")
    print(f"  {'comparator':24s} {'d@162':>9s} {'d@271':>9s} {'change':>9s} "
          f"{'W/T/L@271':>11s} {'favourable starts':>18s}")
    agg = {}
    for c in COMPS:
        d271 = [float((auc(new, s, OA) - auc(new, s, c)).mean()) for s in STARTS]
        d162 = [float((auc(old, s, OA) - auc(old, s, c)).mean()) for s in STARTS]
        w = sum(int(((auc(new, s, OA) - auc(new, s, c)) < 0).sum()) for s in STARTS)
        ls = sum(int(((auc(new, s, OA) - auc(new, s, c)) > 0).sum()) for s in STARTS)
        agg[c] = {"mean_diff_162": float(np.mean(d162)),
                  "mean_diff_271": float(np.mean(d271)),
                  "change": float(np.mean(d271) - np.mean(d162)),
                  "wins": w, "ties": 15 - w - ls, "losses": ls,
                  "per_start_271": dict(zip(STARTS, d271)),
                  "per_start_162": dict(zip(STARTS, d162)),
                  "n_starts_favourable_271": int(sum(1 for x in d271 if x < 0))}
        v = agg[c]
        print(f"  {LAB[c]:24s} {v['mean_diff_162']:+9.4f} {v['mean_diff_271']:+9.4f} "
              f"{v['change']:+9.4f} {w}/{v['ties']}/{ls:<5d} "
              f"{v['n_starts_favourable_271']:>14d}/3")

    # ---- round-zero diagnostics at 271 ------------------------------------
    print("\nROUND-ZERO POSTERIOR DIAGNOSTICS AT BUDGET 271 (162 in brackets)")
    bench = load_benchmark("alphabet_k6", ROOT / "data/processed")
    src, dst = directed_edges(bench.graph)
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    prev = json.loads((ROOT / "results/phase3b_diagnostic/"
                       "diagnostic_summary.json").read_text())
    diag_rows = []
    print(f"  {'start':6s} {'nRMSE':>14s} {'spearman':>15s} {'edgeacc':>15s} "
          f"{'trafficSp':>15s} {'trafficJS':>15s} {'unreach':>15s}")
    for s in STARTS:
        spec = next(x for x in cfg["starts"] if x["sequence"] == s)
        start = int(spec["node"])
        bg = build_beneficial_graph(bench.graph, bench.fitness, rule)
        _, tr = endpoint_distribution_and_traffic(bg, start, order=fitness_order(bg))
        tt = np.zeros(src.size)
        ss = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
        for a, b, t in zip(ss, bg.indices, tr):
            tt[slot[(int(a), int(b))]] += t
        acc = []
        for sd in sched[s]:
            idx = nested_indices(bench, int(sd))
            obs = bench.reveal(idx, noise_mode="deposited")
            model = fit_frozen_model(bench, obs, "calibrated_pairwise",
                                     cfg["model"], "coherent_uninflated")
            held = np.setdiff1d(np.arange(bench.n_nodes), idx)
            mu = model.base.predict_mean(bench.sequences[held])
            truth = bench.fitness[held]
            pm = model.base.predict_mean(bench.sequences)
            dt = bench.fitness[dst] - bench.fitness[src]
            dp = pm[dst] - pm[src]
            land = model.sample_joint(bench.sequences, 64,
                                      seed=50_000 + 31 * int(sd))
            _, pt = posterior_endpoints(land, bench.graph, start, rule,
                                        with_traffic=True)
            rel = (pt > 0) | (tt > 0)
            pn = pt / pt.sum() if pt.sum() else pt
            tn = tt / tt.sum() if tt.sum() else tt
            acc.append({
                "normalised_rmse": float(np.sqrt(np.mean((mu - truth) ** 2))
                                         / truth.std(ddof=1)),
                "spearman_fitness": float(spearmanr(mu, truth).statistic),
                "edge_ordering_accuracy": float(np.mean((dp > 0) == (dt > 0))),
                "spearman_traffic": float(spearmanr(pt[rel], tt[rel]).statistic),
                "jensen_shannon_traffic_nats": float(jensen_shannon(pn, tn)),
                "fraction_predicted_mass_on_unreachable_edges":
                    float(pt[tt <= 0].sum() / pt.sum()) if pt.sum() else 0.0})
        m = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        diag_rows.append({"start": s, "budget": 271, **m})
        o = {**prev["surrogate_quality"][f"k6_{s}"],
             **prev["traffic_quality"][f"k6_{s}"]}
        print(f"  {s:6s} "
              f"{m['normalised_rmse']:8.4f}[{o['normalised_rmse']:.3f}] "
              f"{m['spearman_fitness']:9.4f}[{o['spearman_fitness']:.3f}] "
              f"{m['edge_ordering_accuracy']:9.4f}[{o['edge_ordering_accuracy']:.3f}] "
              f"{m['spearman_traffic']:9.4f}[{o['spearman_traffic']:.3f}] "
              f"{m['jensen_shannon_traffic_nats']:9.4f}[{o['jensen_shannon_traffic_nats']:.3f}] "
              f"{m['fraction_predicted_mass_on_unreachable_edges']:9.4f}"
              f"[{o['fraction_predicted_mass_on_unreachable_edges']:.3f}]")

    with (OUT / "per_start_statistics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_rows[0])); w.writeheader()
        w.writerows(per_rows)
    with (OUT / "paired_comparisons.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0])); w.writeheader()
        w.writerows(comp_rows)
    (OUT / "final_analysis.json").write_text(json.dumps(
        {"per_start": per_rows, "per_start_comparisons": comp_rows,
         "aggregate_162_vs_271": agg, "diagnostics_271": diag_rows,
         "diagnostics_162": {f"k6_{s}": {
             **prev["surrogate_quality"][f"k6_{s}"],
             **prev["traffic_quality"][f"k6_{s}"]} for s in STARTS}},
        indent=2, sort_keys=True, default=str))
    print("\nwrote per_start_statistics.csv, paired_comparisons.csv, "
          "final_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
