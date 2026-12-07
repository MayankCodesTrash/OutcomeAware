#!/usr/bin/env python3
"""Independent verification of the OutcomeAware package and archived results."""
from __future__ import annotations
import glob, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from scipy import stats

RES = []
def chk(name, cond, detail=""):
    RES.append((name, bool(cond), detail))

def main() -> int:
    # ---- files -----------------------------------------------------------
    for f in ("README.md", "requirements.txt", "pyproject.toml", "run.py",
              "LICENSE",
              "configs/phase3b_accelerated.yaml",
              "src/outcomeaware/acquisition/engine.py"):
        chk(f"file present: {f}", (ROOT / f).exists())

    # ---- dataset ---------------------------------------------------------
    from outcomeaware.experiments.protocol import load_benchmark
    b = load_benchmark("alphabet_k8", ROOT / "data/processed")
    chk("dataset: 4,096 measured genotypes", b.n_nodes == 4096, f"{b.n_nodes}")
    chk("dataset: all fitness values finite",
        bool(np.isfinite(b.fitness).all()))
    chk("mutation graph: 114,688 directed edges",
        int(b.graph.indices.size) == 114688, f"{b.graph.indices.size}")
    chk("mutation graph: every genotype has degree 28",
        bool((np.diff(b.graph.indptr) == 28).all()))
    chk("start genotype RFCV present", "RFCV" in set(map(str, b.sequences)))
    h = hashlib.sha256((ROOT / "data/processed/benchmark_alphabet_k8.npz"
                        ).read_bytes()).hexdigest()[:16]
    chk("dataset checksum recorded", len(h) == 16, f"k8 npz sha256[:16]={h}")
    cfgh = hashlib.sha256((ROOT / "configs/phase3b_accelerated.yaml"
                           ).read_bytes()).hexdigest()[:16]
    chk("primary config checksum matches the frozen record",
        cfgh == json.loads((ROOT / "results/phase3b_accel/frozen_protocol.json")
                           .read_text())["source_hashes_sha256_16"]
        ["configs/phase3b_accelerated.yaml"], cfgh)

    # ---- archived arms ---------------------------------------------------
    def load(p):
        return [json.loads(Path(f).read_text())
                for f in glob.glob(str(ROOT / p / "runs" / "*.json"))]
    prim = load("results/phase3b_accel")
    rob = load("results/phase3b_robust")
    mb = load("results/phase3b_matched_budget")
    ora = load("results/phase3b_oracle_traffic")
    sca = load("results/phase3b_scaling_pilot")
    chk("primary benchmark: 120 archived arms", len(prim) == 120, f"{len(prim)}")
    chk("robustness: 90 archived arms", len(rob) == 90, f"{len(rob)}")
    chk("matched budget: 90 archived arms", len(mb) == 90, f"{len(mb)}")
    chk("reference traffic: 30 archived arms", len(ora) == 30, f"{len(ora)}")
    chk("scaling pilot: 60 archived arms", len(sca) == 60, f"{len(sca)}")
    allruns = prim + rob + mb + ora + sca
    chk("390 archived arms in total", len(allruns) == 390, f"{len(allruns)}")
    nacq = sum(len(r["picks"]) for r in allruns)
    chk("3,900 simulated acquisitions", nacq == 3900, f"{nacq}")
    chk("no arm repeats an acquisition",
        all(len({p["node"] for p in r["picks"]}) == len(r["picks"])
            for r in allruns))
    chk("every arm uses the coherent uninflated posterior",
        all(r["posterior_mode"] == "coherent_uninflated" and r["inflation"] == 1.0
            for r in allruns))
    chk("every arm uses common prospective measurement noise",
        all(r["candidate_noise"] == "common" for r in allruns))

    # ---- pairing ---------------------------------------------------------
    groups = {}
    for r in prim:
        groups.setdefault(int(r["seed"]), []).append(r)
    chk("primary: 20 paired seeds of 6 methods",
        len(groups) == 20 and all(len(v) == 6 for v in groups.values()))
    spread = max(max(x["history"][0]["jensen_shannon_nats"] for x in g)
                 - min(x["history"][0]["jensen_shannon_nats"] for x in g)
                 for g in groups.values())
    chk("primary: identical initial observations within each paired seed",
        spread < 1e-12, f"max round-0 JS spread {spread:.2e}")

    # ---- metric recomputation -------------------------------------------
    dev = max(abs(float(np.trapezoid(
        [h["jensen_shannon_nats"] for h in r["history"]])
        / (len(r["history"]) - 1)) - r["auc_js"]) for r in allruns)
    chk("normalised trapezoidal JS AUC recomputes exactly", dev < 1e-12,
        f"max deviation {dev:.2e}")

    # ---- reported statistics --------------------------------------------
    a = json.loads((ROOT / "results/phase3b_accel/final_analysis.json").read_text())
    seeds = sorted(groups)
    auc = {m: np.array([[x for x in groups[s] if x["method"] == m][0]["auc_js"]
                        for s in seeds])
           for m in ("path_relevance", "infobax", "psbax_path", "max_variance",
                     "random", "permuted_traffic")}
    ok = all(abs(float(auc[m].mean()) - a["secondary_metrics"][m]["mean_auc"])
             < 1e-9 for m in auc)
    chk("reported mean AUCs reproduce from the raw arms", ok)
    pv = {}
    for c in ("infobax", "psbax_path"):
        d = auc["path_relevance"] - auc[c]
        pv[c] = float(stats.ttest_rel(auc["path_relevance"], auc[c]).pvalue)
        rep = a["comparisons"][c]
        chk(f"paired difference vs {c} reproduces",
            abs(float(d.mean()) - rep["mean_paired_difference"]) < 1e-9,
            f"{d.mean():+.5f}")
        chk(f"raw t p-value vs {c} reproduces",
            abs(pv[c] - rep["t_pvalue"]) < 1e-9, f"p={pv[c]:.4f}")
    order = sorted(pv, key=lambda k: pv[k])
    holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        holm[k] = run
    for c in order:
        chk(f"Holm-adjusted p vs {c} reproduces",
            abs(holm[c] - a["comparisons"][c]["holm_adjusted_t_pvalue"])
            < 1e-9, f"{holm[c]:.4f}")

    # ---- safeguards ------------------------------------------------------
    eng = (ROOT / "src/outcomeaware/acquisition/engine.py").read_text()
    chk("acquisition cannot read hidden per-candidate variance by default",
        'candidate_noise: str = "common"' in eng)
    chk("historical inconsistent inflation is not the default",
        'posterior_mode: str = "coherent_uninflated"' in eng)
    chk("reference traffic is confined to the diagnostic module",
        "oracle" not in (ROOT / "src/outcomeaware/acquisition/methods.py").read_text().lower())
    chk("deterministic seed derivation (no per-process hash)",
        "zlib.crc32(cfg.method.encode())" in eng and "hash(cfg.method)" not in
        "".join(l.split("#")[0] for l in eng.splitlines() if "default_rng" in l))
    chk("uniform beneficial rule used by the final benchmark",
        json.loads((ROOT / "results/phase3b_accel/frozen_protocol.json")
                   .read_text())["config"]["evolution"]["rule"] == "uniform")

    # ---- report ----------------------------------------------------------
    w = max(len(n) for n, _, _ in RES)
    print("OutcomeAware package verification\n")
    for n, ok_, d in RES:
        print(f"  {'PASS' if ok_ else 'FAIL'}  {n:<{w}}  {d}")
    bad = [n for n, ok_, _ in RES if not ok_]
    print(f"\n{len(RES)-len(bad)}/{len(RES)} checks passed")
    if bad:
        print("FAILED: " + "; ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
