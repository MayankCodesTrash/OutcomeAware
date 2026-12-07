#!/usr/bin/env python3
"""diagnose the k6 generalization failure."""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from outcomeaware.acquisition.engine import fit_frozen_model  # noqa: E402
from outcomeaware.evolution.endpoints import (  # noqa: E402
    endpoint_distribution_and_traffic,
    fitness_order,
    jensen_shannon,
)
from outcomeaware.evolution.transitions import (  # noqa: E402
    TransitionModel,
    build_beneficial_graph,
)
from outcomeaware.experiments.endpoint_posterior import posterior_endpoints  # noqa: E402
from outcomeaware.experiments.protocol import load_benchmark  # noqa: E402
from outcomeaware.experiments.trial import directed_edges  # noqa: E402

OUT = ROOT / "results/phase3b_diagnostic"
N_TRAFFIC = 64
MC_CHECK_SAMPLES = 256
# Predetermined MC subset: the FIRST seed of each condition. Declared before
# any result was inspected; not chosen on favourability.
MC_SUBSET_RULE = "first frozen seed of each of the four conditions"


def true_traffic(bench, rule, start, n_edges, slot):
    bg = build_beneficial_graph(bench.graph, bench.fitness, rule)
    dist, tr = endpoint_distribution_and_traffic(bg, int(start),
                                                 order=fitness_order(bg))
    out = np.zeros(n_edges)
    s = np.repeat(np.arange(bg.n_nodes), np.diff(bg.indptr))
    for a, b, t in zip(s, bg.indices, tr):
        out[slot[(int(a), int(b))]] += t
    return out


def traffic_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Compare predicted and true edge traffic."""
    rel = (pred > 0) | (true > 0)
    sp = (float(spearmanr(pred[rel], true[rel]).statistic) if rel.sum() > 2
          else float("nan"))
    pn = pred / pred.sum() if pred.sum() > 0 else pred
    tn = true / true.sum() if true.sum() > 0 else true
    order_p = np.argsort(-pred, kind="stable")
    order_t = np.argsort(-true, kind="stable")
    out = {
        "n_relevant_edges": int(rel.sum()),
        "n_true_nonzero_edges": int((true > 0).sum()),
        "n_pred_nonzero_edges": int((pred > 1e-9).sum()),
        "spearman_traffic": sp,
        "normalised_l1": float(np.abs(pn - tn).sum()),
        "jensen_shannon_traffic_nats": float(jensen_shannon(pn, tn)),
        "fraction_predicted_mass_on_unreachable_edges":
            float(pred[true <= 0].sum() / pred.sum()) if pred.sum() > 0 else 0.0,
        "true_expected_walk_length": float(true.sum()),
        "predicted_expected_walk_length": float(pred.sum()),
    }
    for k in (10, 50):
        out[f"top{k}_overlap"] = int(len(set(order_p[:k].tolist())
                                         & set(order_t[:k].tolist())))
        out[f"fraction_true_traffic_in_top{k}_predicted"] = (
            float(true[order_p[:k]].sum() / true.sum()) if true.sum() > 0
            else float("nan"))
    return out


def analyse_condition(name, slice_name, start, seeds, cfg, rule, mc_seed):
    bench = load_benchmark(slice_name, ROOT / "data/processed")
    src, dst = directed_edges(bench.graph)
    n_edges = int(src.size)
    slot = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(src, dst))}
    tt = true_traffic(bench, rule, start, n_edges, slot)

    budget = cfg["budget"]
    post_rows, traf_rows, mc_rows = [], [], []
    d = None
    for seed in seeds:
        idx = bench.sample_indices(budget, seed=seed)
        obs = bench.reveal(idx, noise_mode="deposited")
        model = fit_frozen_model(bench, obs, "calibrated_pairwise",
                                 cfg["model"], "coherent_uninflated")
        base = model.base
        d = int(base.encoder.dimension)

        phi_obs = base.encoder.transform(np.asarray(obs.sequences))
        held = np.setdiff1d(np.arange(bench.n_nodes), idx)
        mu = base.predict_mean(bench.sequences[held])
        var = base.predict_variance(bench.sequences[held])
        truth = bench.fitness[held]
        nse = bench.fitness_var[held]          # retrospective scoring only
        resid = mu - truth
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        sd_held = float(truth.std(ddof=1))
        z = resid / np.sqrt(var + nse)

        # Edge ordering accuracy over all directed edges. Each edge appears
        # with its reverse, so the two classes are balanced by construction;
        # the "balanced" figure is reported over edges whose true difference
        # exceeds the typical measurement noise.
        pm = base.predict_mean(bench.sequences)
        dtrue = bench.fitness[dst] - bench.fitness[src]
        dpred = pm[dst] - pm[src]
        acc = float(np.mean((dpred > 0) == (dtrue > 0)))
        thr = float(np.sqrt(np.median(bench.fitness_var)))
        big = np.abs(dtrue) > thr
        acc_big = float(np.mean((dpred[big] > 0) == (dtrue[big] > 0)))

        post_rows.append({
            "condition": name, "slice": slice_name, "seed": int(seed),
            "n_genotypes": int(bench.n_nodes), "feature_dim": d,
            "budget": int(budget),
            "observations_per_feature": budget / d,
            "effective_rank_design": int(np.linalg.matrix_rank(phi_obs)),
            "fitted_extra_noise_sd": float(base.prior.extra_noise_sd),
            "mean_prior_sd": float(base._prior_sd_vector().mean()),
            "posterior_cov_trace_per_feature":
                float(np.trace(base.parameter_covariance()) / d),
            "heldout_rmse": rmse,
            "heldout_sd": sd_held,
            "normalised_rmse": rmse / sd_held,
            "spearman_fitness": float(spearmanr(mu, truth).statistic),
            "edge_ordering_accuracy": acc,
            "edge_ordering_accuracy_above_noise": acc_big,
            "calibration_z_sd": float(z.std(ddof=1)),
            "calibration_coverage_90": float(np.mean(np.abs(z) <= 1.645)),
        })

        land = model.sample_joint(bench.sequences, N_TRAFFIC,
                                  seed=50_000 + 31 * int(seed) + 0)
        _, pt = posterior_endpoints(land, bench.graph, start, rule,
                                    with_traffic=True)
        traf_rows.append({"condition": name, "seed": int(seed),
                          **traffic_metrics(pt, tt)})

        if int(seed) == mc_seed:
            land2 = model.sample_joint(bench.sequences, MC_CHECK_SAMPLES,
                                       seed=50_000 + 31 * int(seed) + 0)
            _, pt2 = posterior_endpoints(land2, bench.graph, start, rule,
                                         with_traffic=True)
            m64 = traffic_metrics(pt, tt)
            m256 = traffic_metrics(pt2, tt)
            mc_rows.append({
                "condition": name, "seed": int(seed),
                "spearman_64": m64["spearman_traffic"],
                "spearman_256": m256["spearman_traffic"],
                "js_64": m64["jensen_shannon_traffic_nats"],
                "js_256": m256["jensen_shannon_traffic_nats"],
                "l1_64": m64["normalised_l1"], "l1_256": m256["normalised_l1"],
                "unreachable_mass_64":
                    m64["fraction_predicted_mass_on_unreachable_edges"],
                "unreachable_mass_256":
                    m256["fraction_predicted_mass_on_unreachable_edges"],
                "spearman_64_vs_256": float(spearmanr(pt, pt2).statistic),
            })
    return post_rows, traf_rows, mc_rows, d


def main() -> int:
    acc = yaml.safe_load((ROOT / "configs/phase3b_accelerated.yaml").read_text())
    rob = yaml.safe_load((ROOT / "configs/phase3b_robust.yaml").read_text())
    ev = acc["evolution"]
    rule = TransitionModel(rule=ev["rule"], delta_abs=float(ev["delta_abs"]),
                           delta_sigma=float(ev["delta_sigma"]))

    b8 = load_benchmark("alphabet_k8", ROOT / "data/processed")
    conditions = [
        ("k8_RFCV", "alphabet_k8",
         int(b8.starts[acc["benchmark"]["start"]]["node"]),
         list(range(52_000, 52_020)),
         {"budget": acc["acquisition"]["budget"], "model": acc["model"]}),
    ]
    for s in rob["starts"]:
        conditions.append((
            f"k6_{s['sequence']}", "alphabet_k6", int(s["node"]),
            rob["seeds"]["schedule"][s["sequence"]],
            {"budget": rob["acquisition"]["budget"], "model": rob["model"]}))

    post, traf, mc = [], [], []
    dims = {}
    for name, sl, start, seeds, cfg in conditions:
        p, t, m, d = analyse_condition(name, sl, start, seeds, cfg, rule,
                                       mc_seed=int(seeds[0]))
        post += p; traf += t; mc += m
        dims[name] = d
        print(f"  {name}: {len(seeds)} states, d={d}", flush=True)

    # ---- 1. information budget --------------------------------------------
    print("\n1. INFORMATION BUDGET (verified from the implementation)")
    print(f"  {'condition':12s} {'genos':>6s} {'d':>5s} {'budget':>7s} "
          f"{'n/d':>6s} {'effrank':>8s} {'noise sd':>9s} {'trCov/d':>9s}")
    info = {}
    for name in dict.fromkeys(r["condition"] for r in post):
        rs = [r for r in post if r["condition"] == name]
        info[name] = {
            "n_genotypes": rs[0]["n_genotypes"], "feature_dim": rs[0]["feature_dim"],
            "budget": rs[0]["budget"],
            "observations_per_feature": rs[0]["observations_per_feature"],
            "mean_effective_rank": float(np.mean([r["effective_rank_design"] for r in rs])),
            "mean_fitted_extra_noise_sd": float(np.mean([r["fitted_extra_noise_sd"] for r in rs])),
            "mean_prior_sd": float(np.mean([r["mean_prior_sd"] for r in rs])),
            "mean_posterior_cov_trace_per_feature":
                float(np.mean([r["posterior_cov_trace_per_feature"] for r in rs])),
        }
        v = info[name]
        print(f"  {name:12s} {v['n_genotypes']:6d} {v['feature_dim']:5d} "
              f"{v['budget']:7d} {v['observations_per_feature']:6.3f} "
              f"{v['mean_effective_rank']:8.1f} "
              f"{v['mean_fitted_extra_noise_sd']:9.4f} "
              f"{v['mean_posterior_cov_trace_per_feature']:9.5f}")

    # ---- 3. surrogate quality ---------------------------------------------
    print("\n3. FITNESS SURROGATE QUALITY (mean over seeds)")
    print(f"  {'condition':12s} {'nRMSE':>7s} {'RMSE':>7s} {'sd(y)':>7s} "
          f"{'spearman':>9s} {'edgeacc':>8s} {'edge>noise':>11s} "
          f"{'z sd':>6s} {'cov90':>6s}")
    surro = {}
    for name in info:
        rs = [r for r in post if r["condition"] == name]
        g = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
        surro[name] = {k: g(k) for k in
                       ("normalised_rmse", "heldout_rmse", "heldout_sd",
                        "spearman_fitness", "edge_ordering_accuracy",
                        "edge_ordering_accuracy_above_noise",
                        "calibration_z_sd", "calibration_coverage_90")}
        v = surro[name]
        print(f"  {name:12s} {v['normalised_rmse']:7.4f} {v['heldout_rmse']:7.4f} "
              f"{v['heldout_sd']:7.4f} {v['spearman_fitness']:9.4f} "
              f"{v['edge_ordering_accuracy']:8.4f} "
              f"{v['edge_ordering_accuracy_above_noise']:11.4f} "
              f"{v['calibration_z_sd']:6.2f} {v['calibration_coverage_90']:6.3f}")

    # ---- 4. traffic fidelity ----------------------------------------------
    print("\n4. TRAFFIC FIDELITY vs TRUE TRAVERSAL PROBABILITIES (mean)")
    print(f"  {'condition':12s} {'spearman':>9s} {'L1':>6s} {'JS':>7s} "
          f"{'top10':>6s} {'top50':>6s} {'unreach':>8s} {'tru len':>8s} "
          f"{'pred len':>9s}")
    tq = {}
    for name in info:
        rs = [r for r in traf if r["condition"] == name]
        g = lambda k: float(np.nanmean([r[k] for r in rs]))  # noqa: E731
        tq[name] = {k: g(k) for k in
                    ("spearman_traffic", "normalised_l1",
                     "jensen_shannon_traffic_nats", "top10_overlap",
                     "top50_overlap",
                     "fraction_predicted_mass_on_unreachable_edges",
                     "fraction_true_traffic_in_top10_predicted",
                     "fraction_true_traffic_in_top50_predicted",
                     "true_expected_walk_length",
                     "predicted_expected_walk_length",
                     "n_true_nonzero_edges", "n_pred_nonzero_edges")}
        v = tq[name]
        print(f"  {name:12s} {v['spearman_traffic']:9.4f} "
              f"{v['normalised_l1']:6.3f} "
              f"{v['jensen_shannon_traffic_nats']:7.4f} "
              f"{v['top10_overlap']:6.1f} {v['top50_overlap']:6.1f} "
              f"{v['fraction_predicted_mass_on_unreachable_edges']:8.4f} "
              f"{v['true_expected_walk_length']:8.3f} "
              f"{v['predicted_expected_walk_length']:9.3f}")

    # ---- 5. Monte Carlo ----------------------------------------------------
    print(f"\n5. MONTE CARLO CHECK ({MC_SUBSET_RULE})")
    print(f"  {'condition':12s} {'sp64':>7s} {'sp256':>7s} {'JS64':>7s} "
          f"{'JS256':>7s} {'L1_64':>6s} {'L1_256':>7s} {'sp(64,256)':>11s}")
    for r in mc:
        print(f"  {r['condition']:12s} {r['spearman_64']:7.4f} "
              f"{r['spearman_256']:7.4f} {r['js_64']:7.4f} {r['js_256']:7.4f} "
              f"{r['l1_64']:6.3f} {r['l1_256']:7.3f} "
              f"{r['spearman_64_vs_256']:11.4f}")

    # ---- 6. association with acquisition outcome ---------------------------
    print("\n6. ASSOCIATION WITH ACQUISITION ADVANTAGE (descriptive)")
    adv = {}
    acc_runs = {(r["method"], int(r["seed"])): r for r in
                (json.loads(Path(f).read_text()) for f in
                 glob.glob(str(ROOT / "results/phase3b_accel/runs/*.json")))}
    rob_runs = {}
    for f in glob.glob(str(ROOT / "results/phase3b_robust/runs/*.json")):
        r = json.loads(Path(f).read_text())
        rob_runs[(r["start_sequence"], r["method"], int(r["seed"]))] = r
    comps = ("infobax", "max_variance", "random", "permuted_traffic")
    for name in info:
        if name == "k8_RFCV":
            seeds = list(range(52_000, 52_020))
            get = lambda m, s: acc_runs[(m, s)]["auc_js"]  # noqa: E731
        else:
            tag = name.split("_")[1]
            seeds = rob["seeds"]["schedule"][tag]
            get = lambda m, s, t=tag: rob_runs[(t, m, s)]["auc_js"]  # noqa: E731
        adv[name] = {c: float(np.mean([get("path_relevance", s) - get(c, s)
                                       for s in seeds])) for c in comps}
    print(f"  {'condition':12s} {'sp(traffic)':>12s} {'nRMSE':>7s}" +
          "".join(f"{'d_' + c:>18s}" for c in comps))
    for name in info:
        print(f"  {name:12s} {tq[name]['spearman_traffic']:12.4f} "
              f"{surro[name]['normalised_rmse']:7.4f}" +
              "".join(f"{adv[name][c]:+18.4f}" for c in comps))

    # ---- 7. runtime ----------------------------------------------
    d6, d8 = dims["k6_PIPG"], dims["k8_RFCV"]
    target = int(round(acc["acquisition"]["budget"] / d8 * d6))
    print(f"\n7. TASK 11B SIZING   k8 n/d = {acc['acquisition']['budget']/d8:.3f}; "
          f"k6 matched budget = round({acc['acquisition']['budget']}/{d8}*{d6}) "
          f"= {target}")

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "posterior_quality.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(post[0])); w.writeheader()
        w.writerows(post)
    with (OUT / "traffic_quality.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(traf[0])); w.writeheader()
        w.writerows(traf)
    (OUT / "diagnostic_summary.json").write_text(json.dumps({
        "information_budget": info, "surrogate_quality": surro,
        "traffic_quality": tq, "monte_carlo_check": mc,
        "mc_subset_rule": MC_SUBSET_RULE,
        "acquisition_advantage": adv,
        "matched_budget_for_k6": target,
        "feature_dims": dims,
    }, indent=2, sort_keys=True, default=str))
    print(f"\nwrote posterior_quality.csv, traffic_quality.csv, "
          f"diagnostic_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
