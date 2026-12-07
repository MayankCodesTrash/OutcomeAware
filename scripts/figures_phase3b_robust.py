#!/usr/bin/env python3
"""robustness figures, PNG and SVG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / "results/phase3b_robust"
FIGS = OUT / "figures"
SERIES = {"path_relevance": "#2a78d6", "infobax": "#eb6834",
          "psbax_path": "#1baf7a", "max_variance": "#9558b2",
          "random": "#eda100", "permuted_traffic": "#c2447a"}
LABEL = {"path_relevance": "OutcomeAware-Path", "infobax": "InfoBAX-Path",
         "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
         "random": "Random", "permuted_traffic": "Permuted traffic"}
ORDER = list(SERIES)
STARTS = ("PIPG", "QKCH", "KDCT")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#1a1a19", "#5c5b55", "#e4e3de"


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3, color=GRID)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, facecolor=SURFACE,
                    bbox_inches="tight")
    plt.close(fig)


def f1(a):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), facecolor=SURFACE,
                             sharey=False)
    x = np.arange(11)
    for ax, s in zip(axes, STARTS):
        style(ax)
        spec = a["per_start"][s]["start_characteristics"]
        for m in ORDER:
            c = a["learning_curves"][s][m]
            mu, se = np.array(c["mean"]), np.array(c["sem"])
            ax.fill_between(x, mu - se, mu + se, color=SERIES[m], alpha=0.12,
                            lw=0)
            ax.plot(x, mu, color=SERIES[m], lw=1.9, label=LABEL[m],
                    solid_capstyle="round", zorder=3)
        ax.set_xticks(x)
        ax.set_title(f"{s} · pct {spec['fitness_percentile']:.0f} · "
                     f"{spec['n_reachable_endpoints']} endpoints · "
                     f"H={spec['endpoint_entropy_nats']:.2f}",
                     fontsize=10.5, color=INK, loc="left", pad=9)
        ax.set_xlabel("acquisition round", fontsize=9.5, color=INK2)
    axes[0].set_ylabel("endpoint JS divergence (nats)", fontsize=10, color=INK2)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=9.5, labelcolor=INK2, ncol=6,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Figure R1 · Learning curves by starting genotype "
                 "(mean of 5 paired seeds, ±1 SEM; lower is better)",
                 fontsize=12.5, color=INK, x=0.006, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, "figureR1_learning_curves_by_start")


def f2(a):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, STARTS):
        style(ax)
        for i, m in enumerate(ORDER):
            v = np.array(a["learning_curves"][s][m]["per_seed_auc"])
            ax.plot(i + rng.uniform(-0.15, 0.15, v.size), v, "o", ms=5,
                    color=SERIES[m], mec=SURFACE, mew=0.8, alpha=0.6, zorder=3)
            mu = v.mean()
            se = v.std(ddof=1) / np.sqrt(v.size)
            ax.plot([i - 0.3, i + 0.3], [mu, mu], color=SERIES[m], lw=2.6,
                    zorder=4)
            ax.plot([i, i], [mu - 1.96 * se, mu + 1.96 * se], color=SERIES[m],
                    lw=1.8, zorder=4)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([LABEL[m].split()[0] for m in ORDER], fontsize=8.5,
                           color=INK2, rotation=30, ha="right")
        ax.set_title(s, fontsize=11, color=INK, loc="left", pad=9)
    axes[0].set_ylabel("AUC of endpoint JS divergence (nats)", fontsize=10,
                       color=INK2)
    fig.suptitle("Figure R2 · Per-start method comparison "
                 "(dots = seeds, bar = mean, whisker = 95% interval)",
                 fontsize=12.5, color=INK, x=0.006, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "figureR2_per_start_comparison")


def f3(a):
    comps = [m for m in ORDER if m != "path_relevance"]
    fig, ax = plt.subplots(figsize=(10.4, 5.2), facecolor=SURFACE)
    style(ax)
    ax.axvline(0.0, color=INK2, lw=1.3, zorder=2)
    offs = {"PIPG": +0.26, "QKCH": 0.0, "KDCT": -0.26}
    marks = {"PIPG": "o", "QKCH": "s", "KDCT": "^"}
    for i, c in enumerate(comps):
        y0 = len(comps) - 1 - i
        for s in STARTS:
            v = a["per_start"][s]["comparisons"][c]
            y = y0 + offs[s]
            ax.plot([v["ci95_low"], v["ci95_high"]], [y, y], color=SERIES[c],
                    lw=1.8, alpha=0.75, solid_capstyle="round", zorder=3)
            ax.plot(v["mean_paired_difference"], y, marks[s], ms=7,
                    color=SERIES[c], mec=SURFACE, mew=1.4, zorder=4)
        agg = a["aggregate"][c]["equally_weighted_mean_paired_difference"]
        ax.plot(agg, y0, "|", ms=22, color=INK, mew=2.0, zorder=5)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([LABEL[c] for c in reversed(comps)], fontsize=9.5,
                       color=INK2)
    ax.set_ylim(-0.75, len(comps) - 0.25)
    ax.set_xlabel("paired AUC difference: OutcomeAware-Path − comparator "
                  "(nats)", fontsize=10, color=INK2)
    ax.set_title("Figure R3 · Paired effect sizes across starting conditions",
                 fontsize=12.5, color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, "circle PIPG · square QKCH · triangle KDCT · black "
            "tick = equally weighted aggregate. Bars are 95% intervals on 5 "
            "seeds and are wide.", transform=ax.transAxes, fontsize=8.5,
            color=INK2)
    ax.annotate("← favours OutcomeAware", xy=(0.03, 0.03),
                xycoords="axes fraction", fontsize=9, color=INK2)
    ax.annotate("favours comparator →", xy=(0.74, 0.03),
                xycoords="axes fraction", fontsize=9, color=INK2)
    save(fig, "figureR3_paired_effects_across_starts")


def f4(a):
    fig, ax = plt.subplots(figsize=(9.4, 5.2), facecolor=SURFACE)
    style(ax)
    ax.set_xscale("log")
    marks = {"PIPG": "o", "QKCH": "s", "KDCT": "^"}
    for s in STARTS:
        for m in ORDER:
            v = a["per_start"][s]["methods"][m]
            ax.plot(max(v["mean_acquisition_seconds_per_round"], 1e-3),
                    v["mean_auc"], marks[s], ms=9, color=SERIES[m],
                    mec=SURFACE, mew=1.6, zorder=3)
    for m in ORDER:
        ax.plot([], [], "o", color=SERIES[m], label=LABEL[m])
    for s in STARTS:
        ax.plot([], [], marks[s], color=INK2, label=s)
    ax.set_xlabel("mean acquisition time per round (s, log scale) — "
                  "lower is better", fontsize=10, color=INK2)
    ax.set_ylabel("mean AUC (nats) — lower is better", fontsize=10, color=INK2)
    ax.set_title("Figure R4 · Accuracy versus acquisition cost",
                 fontsize=12.5, color=INK, loc="left", pad=14)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, ncol=3,
              loc="upper left")
    save(fig, "figureR4_accuracy_vs_cost")


def f5(a):
    primary = json.loads(
        (ROOT / "results/phase3b_accel/final_analysis.json").read_text())
    comps = [m for m in ORDER if m != "path_relevance"]
    fig, ax = plt.subplots(figsize=(10.4, 5.0), facecolor=SURFACE)
    style(ax)
    ax.axvline(0.0, color=INK2, lw=1.3, zorder=2)
    for i, c in enumerate(comps):
        y = len(comps) - 1 - i
        p = primary["comparisons"][c]
        ax.plot([p["ci95_low"], p["ci95_high"]], [y + 0.16, y + 0.16],
                color=SERIES[c], lw=2.6, solid_capstyle="round", zorder=3)
        ax.plot(p["mean_paired_difference"], y + 0.16, "o", ms=8,
                color=SERIES[c], mec=SURFACE, mew=1.6, zorder=4)
        agg = a["aggregate"][c]["equally_weighted_mean_paired_difference"]
        ax.plot(agg, y - 0.16, "D", ms=7, color=SERIES[c], mec=SURFACE,
                mew=1.6, alpha=0.65, zorder=4)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([LABEL[c] for c in reversed(comps)], fontsize=9.5,
                       color=INK2)
    ax.set_ylim(-0.7, len(comps) - 0.3)
    ax.set_xlabel("paired AUC difference: OutcomeAware-Path − comparator "
                  "(nats)", fontsize=10, color=INK2)
    ax.set_title("Figure R5 · Primary benchmark versus robustness study",
                 fontsize=12.5, color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, "circle with interval = k8 confirmatory benchmark "
            "(20 seeds, Holm-tested) · diamond = k6 robustness aggregate "
            "(descriptive). Conclusions are kept separate.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    ax.annotate("← favours OutcomeAware", xy=(0.03, 0.04),
                xycoords="axes fraction", fontsize=9, color=INK2)
    save(fig, "figureR5_primary_vs_robustness")


def main() -> int:
    a = json.loads((OUT / "final_analysis.json").read_text())
    f1(a); f2(a); f3(a); f4(a); f5(a)
    print(f"wrote 5 figures (PNG + SVG) to {FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
