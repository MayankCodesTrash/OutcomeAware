#!/usr/bin/env python3
"""Robustness analysis under the frozen protocol."""

from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

OUT = ROOT / "results/phase3b_robust"
OA = "path_relevance"
COMPARATORS = ("infobax", "psbax_path", "max_variance", "random",
               "permuted_traffic")
METHODS = (OA, *COMPARATORS)
LABEL = {OA: "OutcomeAware-Path", "infobax": "InfoBAX-Path",
         "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
         "random": "Random", "permuted_traffic": "Permuted traffic"}
STARTS = ("PIPG", "QKCH", "KDCT")


def paired(t: np.ndarray, c: np.ndarray) -> dict:
    d = t - c
    n = d.size
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    crit = float(stats.t.ppf(0.975, n - 1))
    return {"mean_paired_difference": mean, "sd_paired_difference": sd,
            "ci95_low": mean - crit * se, "ci95_high": mean + crit * se,
            "median_paired_difference": float(np.median(d)),
            "cohens_dz": mean / sd if sd > 0 else float("nan"),
            "wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "losses": int((d > 0).sum()),
            "relative_auc_reduction": float((t.mean() - c.mean()) / c.mean()),
            "n_seeds": int(n)}


def main() -> int:
    cfg = json.loads((OUT / "frozen_protocol.json").read_text())["config"]
    runs = [json.loads(Path(f).read_text())
            for f in sorted(glob.glob(str(OUT / "runs" / "*.json")))]

    # ---- 1. integrity ------------------------------------------------------
    dev = 0.0
    idx = {}
    for r in runs:
        js = np.array([h["jensen_shannon_nats"] for h in r["history"]])
        a = float(np.trapezoid(js) / (js.size - 1))
        dev = max(dev, abs(a - r["auc_js"]))
        idx[(r["start_sequence"], int(r["seed"]), r["method"])] = (r, a)
    print("INTEGRITY")
    print(f"  arms available                         {len(runs)}")
    print(f"  max |recomputed AUC - stored AUC|      {dev:.2e}")
    print(f"  recomputation agrees                   {dev < 1e-12}")

    seeds_by = {s: sorted({k[1] for k in idx if k[0] == s}) for s in STARTS}
    auc = {s: {m: np.array([idx[(s, sd, m)][1] for sd in seeds_by[s]])
               for m in METHODS} for s in STARTS}

    # ---- 2. per start ------------------------------------------------------
    per_start, per_start_rows = {}, []
    for s in STARTS:
        spec = next(x for x in cfg["starts"] if x["sequence"] == s)
        methods_stats, comps = {}, {}
        for m in METHODS:
            rs = [idx[(s, sd, m)][0] for sd in seeds_by[s]]
            fj = np.array([r["history"][-1]["jensen_shannon_nats"] for r in rs])
            tv = np.array([r["history"][-1]["total_variation"] for r in rs])
            rec = np.array([float(r["history"][-1]["top_endpoint_correct"])
                            for r in rs])
            acq = np.array([r["timing"]["acquisition_seconds_total"] / 10
                            for r in rs])
            methods_stats[m] = {
                "mean_auc": float(auc[s][m].mean()),
                "sd_auc": float(auc[s][m].std(ddof=1)),
                "mean_final_js": float(fj.mean()),
                "mean_final_total_variation": float(tv.mean()),
                "dominant_endpoint_recovery_rate": float(rec.mean()),
                "mean_acquisition_seconds_per_round": float(acq.mean()),
            }
            per_start_rows.append({"start": s, "method": m, "label": LABEL[m],
                                   **methods_stats[m]})
        for c in COMPARATORS:
            comps[c] = paired(auc[s][OA], auc[s][c])
        per_start[s] = {"start_characteristics": spec,
                        "methods": methods_stats, "comparisons": comps,
                        "seeds": seeds_by[s]}

        print(f"\nSTART {s}  (pct {spec['fitness_percentile']:.1f}, "
              f"{spec['n_reachable_endpoints']} endpoints, "
              f"H={spec['endpoint_entropy_nats']:.4f} nats, "
              f"P(dom)={spec['dominant_endpoint_probability']:.3f}, "
              f"E[len]={spec['expected_walk_length']:.2f})")
        print(f"  {'method':24s} {'AUC':>8s} {'sd':>7s} {'finalJS':>8s} "
              f"{'TV':>7s} {'domrec':>7s} {'s/rnd':>7s}")
        for m in METHODS:
            v = methods_stats[m]
            print(f"  {LABEL[m]:24s} {v['mean_auc']:8.4f} {v['sd_auc']:7.4f} "
                  f"{v['mean_final_js']:8.4f} "
                  f"{v['mean_final_total_variation']:7.4f} "
                  f"{v['dominant_endpoint_recovery_rate']:7.2f} "
                  f"{v['mean_acquisition_seconds_per_round']:7.3f}")
        print(f"  {'paired vs':24s} {'diff':>9s} {'95% CI':>22s} "
              f"{'rel':>8s} {'W/T/L':>8s}")
        for c in COMPARATORS:
            v = comps[c]
            print(f"  {LABEL[c]:24s} {v['mean_paired_difference']:+9.4f} "
                  f"[{v['ci95_low']:+8.4f},{v['ci95_high']:+8.4f}] "
                  f"{100*v['relative_auc_reduction']:+7.2f}% "
                  f"{v['wins']}/{v['ties']}/{v['losses']:<4d}")

    # ---- 3. aggregate (descriptive; no aggregate test was prespecified) ----
    print("\nAGGREGATE (equal weight across the three starting conditions; "
          "DESCRIPTIVE ONLY)")
    print(f"  {'comparator':24s} {'aggAUC':>8s} {'meandiff':>9s} {'rel':>8s} "
          f"{'W/T/L(15)':>11s} {'favourable starts':>18s}")
    agg_mean_auc_oa = float(np.mean([auc[s][OA].mean() for s in STARTS]))
    aggregate, agg_rows = {}, []
    for c in COMPARATORS:
        per = [per_start[s]["comparisons"][c]["mean_paired_difference"]
               for s in STARTS]
        w = sum(per_start[s]["comparisons"][c]["wins"] for s in STARTS)
        t = sum(per_start[s]["comparisons"][c]["ties"] for s in STARTS)
        ls = sum(per_start[s]["comparisons"][c]["losses"] for s in STARTS)
        agg_c = float(np.mean([auc[s][c].mean() for s in STARTS]))
        aggregate[c] = {
            "aggregate_mean_auc_comparator": agg_c,
            "aggregate_mean_auc_outcomeaware": agg_mean_auc_oa,
            "equally_weighted_mean_paired_difference": float(np.mean(per)),
            "per_start_mean_differences": dict(zip(STARTS, per)),
            "relative_auc_reduction": (agg_mean_auc_oa - agg_c) / agg_c,
            "wins": w, "ties": t, "losses": ls,
            "n_starts_favourable": int(sum(1 for p in per if p < 0)),
            "inference": "descriptive only; the frozen plan specified no "
                         "aggregate hypothesis test",
        }
        v = aggregate[c]
        agg_rows.append({"comparator": c, "label": LABEL[c], **{
            k: val for k, val in v.items()
            if k != "per_start_mean_differences"}})
        print(f"  {LABEL[c]:24s} {agg_c:8.4f} "
              f"{v['equally_weighted_mean_paired_difference']:+9.4f} "
              f"{100*v['relative_auc_reduction']:+7.2f}% "
              f"{w}/{t}/{ls:<5d} {v['n_starts_favourable']:>14d}/3")
    print(f"  {'OutcomeAware-Path':24s} {agg_mean_auc_oa:8.4f}  (reference)")

    # ---- 5. heterogeneity (descriptive, n = 3) -----------------------------
    print("\nHETEROGENEITY vs START CHARACTERISTICS (n=3; descriptive only)")
    print(f"  {'start':6s} {'H':>7s} {'ends':>5s} {'P(dom)':>7s} {'E[len]':>7s} "
          f"{'OA AUC':>8s} {'d vs perm':>10s} {'d vs infobax':>13s} {'s/rnd':>7s}")
    het = {}
    for s in STARTS:
        spec = per_start[s]["start_characteristics"]
        het[s] = {
            "endpoint_entropy_nats": spec["endpoint_entropy_nats"],
            "n_reachable_endpoints": spec["n_reachable_endpoints"],
            "dominant_endpoint_probability":
                spec["dominant_endpoint_probability"],
            "expected_walk_length": spec["expected_walk_length"],
            "outcomeaware_mean_auc": per_start[s]["methods"][OA]["mean_auc"],
            "diff_vs_permuted":
                per_start[s]["comparisons"]["permuted_traffic"]["mean_paired_difference"],
            "diff_vs_infobax":
                per_start[s]["comparisons"]["infobax"]["mean_paired_difference"],
            "acq_seconds_per_round":
                per_start[s]["methods"][OA]["mean_acquisition_seconds_per_round"],
        }
        h = het[s]
        print(f"  {s:6s} {h['endpoint_entropy_nats']:7.4f} "
              f"{h['n_reachable_endpoints']:5d} "
              f"{h['dominant_endpoint_probability']:7.4f} "
              f"{h['expected_walk_length']:7.3f} "
              f"{h['outcomeaware_mean_auc']:8.4f} {h['diff_vs_permuted']:+10.4f} "
              f"{h['diff_vs_infobax']:+13.4f} {h['acq_seconds_per_round']:7.3f}")

    # ---- deliverables ------------------------------------------------------
    with (OUT / "per_start_statistics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_start_rows[0]))
        w.writeheader()
        w.writerows(per_start_rows)
    with (OUT / "aggregate_comparisons.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg_rows[0]))
        w.writeheader()
        w.writerows(agg_rows)

    curves = {s: {m: {"mean": [float(np.mean([
        idx[(s, sd, m)][0]["history"][i]["jensen_shannon_nats"]
        for sd in seeds_by[s]])) for i in range(11)],
        "sem": [float(np.std([
            idx[(s, sd, m)][0]["history"][i]["jensen_shannon_nats"]
            for sd in seeds_by[s]], ddof=1) / np.sqrt(len(seeds_by[s])))
            for i in range(11)],
        "per_seed_auc": auc[s][m].tolist()} for m in METHODS} for s in STARTS}

    (OUT / "final_analysis.json").write_text(json.dumps({
        "study_type": "supplementary within-protein robustness study",
        "integrity": {"n_arms": len(runs),
                      "max_auc_recomputation_deviation": dev,
                      "auc_agrees_with_stored": bool(dev < 1e-12),
                      "config_hash_disclosure":
                          "configs/phase3b_robust.yaml was rewritten by a "
                          "second invocation of the preparation script after "
                          "the original freeze; its hash changed from "
                          "7854edb1cc4213e9 to 7e276d31da27a549. The original "
                          "artifact was overwritten and is NOT recoverable, "
                          "so the claim that only the embedded runtime "
                          "estimate changed CANNOT be verified by diff. It "
                          "rests on the preparation script's logic and on the "
                          "experimental fields matching the frozen protocol."},
        "per_start": per_start, "aggregate": aggregate,
        "heterogeneity": het, "learning_curves": curves,
    }, indent=2, sort_keys=True, default=str))
    print("\nwrote per_start_statistics.csv, aggregate_comparisons.csv, "
          "final_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
