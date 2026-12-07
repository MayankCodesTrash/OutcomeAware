#!/usr/bin/env python3
"""final statistical analysis of the 120-arm benchmark."""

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

RESULTS = ROOT / "results/phase3b_accel"
PRIMARY = ("infobax", "psbax_path")
SECONDARY = ("max_variance", "random", "permuted_traffic")
OA = "path_relevance"
METHODS = (OA, *PRIMARY, *SECONDARY)
LABEL = {
    OA: "OutcomeAware-Path", "infobax": "InfoBAX-Path",
    "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
    "random": "Random", "permuted_traffic": "Permuted traffic",
}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down, with monotonicity enforced."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def paired(treat: np.ndarray, comp: np.ndarray) -> dict:
    d = treat - comp
    n = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    crit = float(stats.t.ppf(0.975, n - 1))
    try:
        w = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        w = float("nan")
    return {
        "mean_auc_outcomeaware": float(treat.mean()),
        "sd_auc_outcomeaware": float(treat.std(ddof=1)),
        "mean_auc_comparator": float(comp.mean()),
        "sd_auc_comparator": float(comp.std(ddof=1)),
        "mean_paired_difference": mean,
        "sd_paired_difference": sd,
        "ci95_low": mean - crit * se, "ci95_high": mean + crit * se,
        "t_pvalue": float(stats.ttest_rel(treat, comp).pvalue),
        "wilcoxon_pvalue": w,
        "median_paired_difference": float(np.median(d)),
        "cohens_dz": mean / sd if sd > 0 else float("nan"),
        "wins_outcomeaware": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
        "losses_outcomeaware": int((d > 0).sum()),
        "relative_auc_reduction": float(
            (treat.mean() - comp.mean()) / comp.mean()),
        "n_seeds": int(n),
    }


def main() -> int:
    runs = [json.loads(Path(f).read_text())
            for f in sorted(glob.glob(str(RESULTS / "runs" / "*.json")))]
    seeds = sorted({int(r["seed"]) for r in runs})

    # ---- 1. design verification -------------------------------------------
    design = {
        "n_arms": len(runs),
        "n_seeds": len(seeds),
        "six_methods_per_seed": all(
            sorted(r["method"] for r in runs if int(r["seed"]) == s)
            == sorted(METHODS) for s in seeds),
        "ten_acquisitions_per_arm": all(len(r["picks"]) == 10 for r in runs),
        "eleven_evaluation_points": all(len(r["history"]) == 11 for r in runs),
    }
    by = {m: {int(r["seed"]): r for r in runs if r["method"] == m}
          for m in METHODS}

    # Recompute normalised trapezoidal AUC from raw trajectories.
    max_dev = 0.0
    auc = {}
    for m in METHODS:
        vals = []
        for s in seeds:
            js = np.array([h["jensen_shannon_nats"]
                           for h in by[m][s]["history"]])
            a = float(np.trapezoid(js) / (js.size - 1))
            max_dev = max(max_dev, abs(a - by[m][s]["auc_js"]))
            vals.append(a)
        auc[m] = np.array(vals)
    design["max_abs_auc_recomputation_deviation"] = float(max_dev)
    design["auc_agrees_with_stored"] = bool(max_dev < 1e-12)

    print("DESIGN VERIFICATION")
    for k, v in design.items():
        print(f"  {k:42s} {v}")

    # ---- 2/3. paired comparisons ------------------------------------------
    comparisons = {c: paired(auc[OA], auc[c]) for c in (*PRIMARY, *SECONDARY)}
    for fam, members in (("primary", PRIMARY), ("secondary", SECONDARY)):
        adj = holm({c: comparisons[c]["t_pvalue"] for c in members})
        adj_w = holm({c: comparisons[c]["wilcoxon_pvalue"] for c in members})
        for c in members:
            comparisons[c]["family"] = fam
            comparisons[c]["holm_adjusted_t_pvalue"] = adj[c]
            comparisons[c]["holm_adjusted_wilcoxon_pvalue"] = adj_w[c]
            comparisons[c]["significant_at_05_adjusted"] = bool(adj[c] < 0.05)

    for fam in ("primary", "secondary"):
        print(f"\n{fam.upper()} COMPARISONS (OutcomeAware-Path minus comparator; "
              "negative favours OutcomeAware)")
        for c, v in comparisons.items():
            if v["family"] != fam:
                continue
            print(f"\n  vs {LABEL[c]}")
            print(f"    AUC  OA {v['mean_auc_outcomeaware']:.4f} "
                  f"(sd {v['sd_auc_outcomeaware']:.4f})   "
                  f"comp {v['mean_auc_comparator']:.4f} "
                  f"(sd {v['sd_auc_comparator']:.4f})")
            print(f"    paired diff {v['mean_paired_difference']:+.5f}  "
                  f"95% CI [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}]  "
                  f"median {v['median_paired_difference']:+.5f}")
            print(f"    t p={v['t_pvalue']:.4f}  Holm p={v['holm_adjusted_t_pvalue']:.4f}"
                  f"  Wilcoxon p={v['wilcoxon_pvalue']:.4f}  dz={v['cohens_dz']:+.3f}")
            print(f"    W/T/L {v['wins_outcomeaware']}/{v['ties']}/"
                  f"{v['losses_outcomeaware']}   relative AUC change "
                  f"{100*v['relative_auc_reduction']:+.2f}%")

    # ---- 4. secondary endpoint metrics -------------------------------------
    print("\nSECONDARY ENDPOINT METRICS (mean over 20 seeds)")
    hdr = (f"  {'method':24s} {'JS init':>8s} {'JS final':>9s} {'improve':>8s} "
           f"{'TV final':>9s} {'dom rec':>8s} {'P(dom)':>8s} {'acq/rnd':>8s}")
    print(hdr)
    secondary = {}
    for m in METHODS:
        hs = [by[m][s]["history"] for s in seeds]
        ji = np.array([h[0]["jensen_shannon_nats"] for h in hs])
        jf = np.array([h[-1]["jensen_shannon_nats"] for h in hs])
        tv = np.array([h[-1]["total_variation"] for h in hs])
        rec = np.array([float(h[-1]["top_endpoint_correct"]) for h in hs])
        pdom = np.array([h[-1]["prob_on_reference_top_endpoint"] for h in hs])
        acq = np.array([by[m][s]["timing"]["acquisition_seconds_total"] / 10
                        for s in seeds])
        secondary[m] = {
            "mean_auc": float(auc[m].mean()), "sd_auc": float(auc[m].std(ddof=1)),
            "mean_js_initial": float(ji.mean()),
            "mean_js_final": float(jf.mean()),
            "sd_js_final": float(jf.std(ddof=1)),
            "mean_absolute_improvement": float((ji - jf).mean()),
            "mean_final_total_variation": float(tv.mean()),
            "dominant_endpoint_recovery_rate": float(rec.mean()),
            "mean_prob_on_true_dominant_endpoint": float(pdom.mean()),
            "mean_acquisition_seconds_per_round": float(acq.mean()),
        }
        v = secondary[m]
        print(f"  {LABEL[m]:24s} {v['mean_js_initial']:8.4f} "
              f"{v['mean_js_final']:9.4f} {v['mean_absolute_improvement']:8.4f} "
              f"{v['mean_final_total_variation']:9.4f} "
              f"{v['dominant_endpoint_recovery_rate']:8.2f} "
              f"{v['mean_prob_on_true_dominant_endpoint']:8.4f} "
              f"{v['mean_acquisition_seconds_per_round']:8.3f}")

    # ---- deliverables ------------------------------------------------------
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "final_statistics.csv").open("w", newline="") as fh:
        cols = ["method", "label"] + list(next(iter(secondary.values())).keys())
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for m in METHODS:
            w.writerow({"method": m, "label": LABEL[m], **secondary[m]})
    with (RESULTS / "paired_comparisons.csv").open("w", newline="") as fh:
        cols = ["comparator", "label"] + list(next(iter(comparisons.values())).keys())
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in (*PRIMARY, *SECONDARY):
            w.writerow({"comparator": c, "label": LABEL[c], **comparisons[c]})

    curves = {m: {"mean": [float(np.mean([by[m][s]["history"][i][
                      "jensen_shannon_nats"] for s in seeds]))
                  for i in range(11)],
                  "sem": [float(np.std([by[m][s]["history"][i][
                      "jensen_shannon_nats"] for s in seeds], ddof=1)
                      / np.sqrt(len(seeds))) for i in range(11)],
                  "per_seed_auc": auc[m].tolist()}
              for m in METHODS}
    (RESULTS / "final_analysis.json").write_text(json.dumps({
        "design_verification": design, "seeds": seeds,
        "metric": "Jensen-Shannon DIVERGENCE in nats; normalised trapezoidal "
                  "AUC over evaluation points 0-10",
        "primary_family": list(PRIMARY), "secondary_family": list(SECONDARY),
        "comparisons": comparisons, "secondary_metrics": secondary,
        "learning_curves": curves,
    }, indent=2, sort_keys=True, default=str))
    print(f"\nwrote final_statistics.csv, paired_comparisons.csv, "
          f"final_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
