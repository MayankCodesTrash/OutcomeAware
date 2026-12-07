#!/usr/bin/env python3
"""Oracle-traffic analysis against the completed benchmarks."""
from __future__ import annotations
import csv, glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, yaml

OUT = ROOT / "results/phase3b_oracle_traffic"
OA, ORA = "path_relevance", "oracle_traffic"
COMPS = ("path_relevance", "permuted_traffic", "infobax", "psbax_path",
         "max_variance", "random")
LAB = {"path_relevance": "OutcomeAware-Path (estimated traffic)",
       "permuted_traffic": "Permuted traffic", "infobax": "InfoBAX-Path",
       "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
       "random": "Random", "oracle_traffic": "OutcomeAware-Path (ORACLE traffic)"}
STARTS = ("PIPG", "QKCH", "KDCT")

def load(d, key):
    out = {}
    for f in glob.glob(str(d / "runs" / "*.json")):
        r = json.loads(Path(f).read_text())
        out[key(r)] = r
    return out

def main() -> int:
    rob = yaml.safe_load((ROOT / "configs/phase3b_robust.yaml").read_text())
    sched = rob["seeds"]["schedule"]
    ora = load(OUT, lambda r: (r["landscape"], r["start_sequence"],
                               int(r["budget"]), int(r["seed"])))
    b162 = load(ROOT / "results/phase3b_robust",
                lambda r: (r["start_sequence"], r["method"], int(r["seed"])))
    b271 = load(ROOT / "results/phase3b_matched_budget",
                lambda r: (r["start_sequence"], r["method"], int(r["seed"])))
    k8 = {(r["method"], int(r["seed"])): r for r in
          (json.loads(Path(f).read_text()) for f in
           glob.glob(str(ROOT / "results/phase3b_accel/runs/*.json")))}

    rows, comp_rows = [], []
    print("ORACLE TRAFFIC vs COMPLETED BENCHMARKS (k6; descriptive)")
    for budget, tab in ((162, b162), (271, b271)):
        print(f"\n  BUDGET {budget}")
        print(f"    {'start':6s} {'oracleAUC':>10s} {'finalJS':>8s} {'TV':>7s} "
              f"{'dom':>5s}   " + "".join(f"{LAB[c].split(' (')[0][:14]:>16s}"
                                          for c in COMPS))
        for s in STARTS:
            seeds = sched[s]
            o = np.array([ora[("k6", s, budget, sd)]["auc_js"] for sd in seeds])
            orr = [ora[("k6", s, budget, sd)] for sd in seeds]
            fj = float(np.mean([r["history"][-1]["jensen_shannon_nats"] for r in orr]))
            tv = float(np.mean([r["history"][-1]["total_variation"] for r in orr]))
            dm = float(np.mean([r["history"][-1]["top_endpoint_correct"] for r in orr]))
            rows.append({"landscape": "k6", "start": s, "budget": budget,
                         "method": ORA, "mean_auc": float(o.mean()),
                         "sd_auc": float(o.std(ddof=1)), "mean_final_js": fj,
                         "mean_final_total_variation": tv,
                         "dominant_endpoint_recovery_rate": dm})
            cells = ""
            for c in COMPS:
                v = np.array([tab[(s, c, sd)]["auc_js"] for sd in seeds])
                d = o - v
                comp_rows.append({"landscape": "k6", "start": s,
                                  "budget": budget, "comparator": c,
                                  "mean_paired_difference": float(d.mean()),
                                  "wins": int((d < 0).sum()),
                                  "ties": int((d == 0).sum()),
                                  "losses": int((d > 0).sum())})
                cells += f"  {d.mean():+7.4f} {int((d<0).sum())}/{int((d>0).sum())}"
            print(f"    {s:6s} {o.mean():10.4f} {fj:8.4f} {tv:7.4f} {dm:5.2f}{cells}")

    print("\n  AGGREGATE k6 (equal weight across starts): oracle minus comparator")
    agg = {}
    for budget, tab in ((162, b162), (271, b271)):
        agg[budget] = {}
        for c in COMPS:
            per = []
            for s in STARTS:
                seeds = sched[s]
                o = np.array([ora[("k6", s, budget, sd)]["auc_js"] for sd in seeds])
                v = np.array([tab[(s, c, sd)]["auc_js"] for sd in seeds])
                per.append(float((o - v).mean()))
            agg[budget][c] = {"mean": float(np.mean(per)),
                              "per_start": dict(zip(STARTS, per)),
                              "n_starts_favourable": int(sum(1 for p in per if p < 0))}
        print(f"    budget {budget}: " + "  ".join(
            f"{LAB[c].split(' (')[0][:12]} {agg[budget][c]['mean']:+.4f}"
            f"({agg[budget][c]['n_starts_favourable']}/3)" for c in COMPS))

    k8rows = []
    have8 = [k for k in ora if k[0] == "k8"]
    if len(have8) == 20:
        seeds = sorted(k[3] for k in have8)
        o = np.array([ora[("k8", "RFCV", 512, sd)]["auc_js"] for sd in seeds])
        print(f"\n  k8 RFCV budget 512 (20 seeds): oracle AUC {o.mean():.4f}")
        for c in COMPS:
            v = np.array([k8[(c, sd)]["auc_js"] for sd in seeds])
            d = o - v
            k8rows.append({"comparator": c, "mean_paired_difference": float(d.mean()),
                           "wins": int((d < 0).sum()), "losses": int((d > 0).sum())})
            print(f"    vs {LAB[c]:38s} {d.mean():+.4f}  W/L "
                  f"{int((d<0).sum())}/{int((d>0).sum())}")
    else:
        print(f"\n  k8: {len(have8)}/20 arms available — not analysed")

    with (OUT / "oracle_statistics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (OUT / "paired_comparisons.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0])); w.writeheader(); w.writerows(comp_rows)
    (OUT / "final_analysis.json").write_text(json.dumps(
        {"k6_per_start": rows, "k6_paired": comp_rows, "k6_aggregate": agg,
         "k8": k8rows, "n_k8_arms": len(have8)}, indent=2, sort_keys=True, default=str))
    print("\nwrote oracle_statistics.csv, paired_comparisons.csv, final_analysis.json")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
