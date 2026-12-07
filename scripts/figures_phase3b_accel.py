#!/usr/bin/env python3
"""the four benchmark figures, PNG and SVG."""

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

RESULTS = ROOT / "results/phase3b_accel"
FIGS = RESULTS / "figures"

# Validated 6-slot categorical palette (light mode, surface #fcfcfb); the
# order is the validated adjacency order and is never cycled.
SERIES = {
    "path_relevance": "#2a78d6",
    "infobax": "#eb6834",
    "psbax_path": "#1baf7a",
    "max_variance": "#9558b2",
    "random": "#eda100",
    "permuted_traffic": "#c2447a",
}
LABEL = {
    "path_relevance": "OutcomeAware-Path", "infobax": "InfoBAX-Path",
    "psbax_path": "PS-BAX-Path", "max_variance": "Max predictive variance",
    "random": "Random", "permuted_traffic": "Permuted traffic",
}
ORDER = list(SERIES)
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


def fig1(a):
    cur = a["learning_curves"]
    n = len(a["seeds"])
    fig, ax = plt.subplots(figsize=(9.0, 5.4), facecolor=SURFACE)
    style(ax)
    x = np.arange(11)
    for m in ORDER:
        mean = np.array(cur[m]["mean"])
        sem = np.array(cur[m]["sem"])
        ax.fill_between(x, mean - sem, mean + sem, color=SERIES[m],
                        alpha=0.13, lw=0, zorder=2)
        ax.plot(x, mean, color=SERIES[m], lw=2.0, label=LABEL[m],
                solid_capstyle="round", zorder=3)
        ax.plot(x[-1], mean[-1], "o", ms=6, color=SERIES[m], mec=SURFACE,
                mew=2, zorder=4)
    ax.set_xticks(x)
    ax.set_xlabel("acquisition round (0 = before any new measurement)",
                  fontsize=10, color=INK2)
    ax.set_ylabel("endpoint Jensen–Shannon divergence (nats)", fontsize=10,
                  color=INK2)
    ax.set_title("Figure 1 · Endpoint prediction learning curves",
                 fontsize=12.5, color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, f"mean over {n} paired seeds; shaded band = ±1 standard "
            "error of the mean. Lower is better.", transform=ax.transAxes,
            fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, ncol=2,
              loc="lower left")
    save(fig, "figure1_learning_curves")


def fig2(a):
    fig, ax = plt.subplots(figsize=(9.0, 5.2), facecolor=SURFACE)
    style(ax)
    rng = np.random.default_rng(0)
    for i, m in enumerate(ORDER):
        v = np.array(a["learning_curves"][m]["per_seed_auc"])
        jit = rng.uniform(-0.17, 0.17, v.size)
        ax.plot(i + jit, v, "o", ms=4.5, color=SERIES[m], mec=SURFACE,
                mew=0.8, alpha=0.55, zorder=3)
        mu, se = v.mean(), v.std(ddof=1) / np.sqrt(v.size)
        ax.plot([i - 0.3, i + 0.3], [mu, mu], color=SERIES[m], lw=2.6,
                solid_capstyle="round", zorder=4)
        ax.plot([i, i], [mu - 1.96 * se, mu + 1.96 * se], color=SERIES[m],
                lw=2.0, zorder=4)
        ax.text(i, mu + 1.96 * se + 0.006, f"{mu:.4f}", ha="center",
                fontsize=8.5, color=INK2, zorder=5)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[m].replace(" ", "\n", 1) for m in ORDER],
                       fontsize=9, color=INK2)
    ax.set_ylabel("normalised AUC of endpoint JS divergence (nats)",
                  fontsize=10, color=INK2)
    ax.set_title("Figure 2 · Competitive AUC comparison", fontsize=12.5,
                 color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, "dots = individual seeds, bar = mean, whisker = 95% "
            "interval of the mean. Lower is better.", transform=ax.transAxes,
            fontsize=9, color=INK2)
    save(fig, "figure2_auc_comparison")


def fig3(a):
    comps = a["comparisons"]
    rows = [c for c in ORDER[1:]]
    fig, ax = plt.subplots(figsize=(9.2, 4.6), facecolor=SURFACE)
    style(ax)
    ax.axvline(0.0, color=INK2, lw=1.3, zorder=2)
    for i, c in enumerate(rows):
        y = len(rows) - 1 - i
        v = comps[c]
        col = SERIES[c]
        ax.plot([v["ci95_low"], v["ci95_high"]], [y, y], color=col, lw=2.6,
                solid_capstyle="round", zorder=3)
        ax.plot(v["mean_paired_difference"], y, "o", ms=8, color=col,
                mec=SURFACE, mew=1.8, zorder=4)
        star = "*" if v["significant_at_05_adjusted"] else "n.s."
        ax.text(v["ci95_high"] + 0.0016, y,
                f"  Holm p={v['holm_adjusted_t_pvalue']:.4f} {star}"
                f"   dz={v['cohens_dz']:+.2f}   W/L "
                f"{v['wins_outcomeaware']}/{v['losses_outcomeaware']}",
                va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[c] for c in reversed(rows)], fontsize=9.5,
                       color=INK2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.055, 0.030)
    ax.set_xlabel("paired difference in AUC: OutcomeAware-Path − comparator "
                  "(nats)", fontsize=10, color=INK2)
    ax.set_title("Figure 3 · Paired effect sizes with 95% confidence intervals",
                 fontsize=12.5, color=INK, loc="left", pad=14)
    ax.annotate("← favours OutcomeAware", xy=(0.02, 0.055),
                xycoords="axes fraction", fontsize=9, color=INK2)
    ax.annotate("favours comparator →", xy=(0.62, 0.055),
                xycoords="axes fraction", fontsize=9, color=INK2)
    ax.text(0.0, 1.015, "* = significant at 0.05 after Holm correction within "
            "its family (primary: InfoBAX-Path, PS-BAX-Path; secondary: the "
            "other three).", transform=ax.transAxes, fontsize=8.5, color=INK2)
    save(fig, "figure3_paired_forest")


def fig4(a):
    sec = a["secondary_metrics"]
    fig, ax = plt.subplots(figsize=(9.2, 5.2), facecolor=SURFACE)
    style(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 4.0)
    for m in ORDER:
        x = sec[m]["mean_acquisition_seconds_per_round"]
        y = sec[m]["mean_auc"]
        se = sec[m]["sd_auc"] / np.sqrt(len(a["seeds"]))
        ax.errorbar(x, y, yerr=1.96 * se, fmt="o", ms=10, color=SERIES[m],
                    mec=SURFACE, mew=2, ecolor=SERIES[m], elinewidth=1.6,
                    capsize=3, zorder=3)
        # Hand-placed offsets: the three path-based methods sit at almost
        # the same x, and PS-BAX-Path collides with max-variance.
        off = {"path_relevance": (14, -4, "left"),
               "infobax": (14, 10, "left"),
               "permuted_traffic": (14, 12, "left"),
               "psbax_path": (0, -20, "center"),
               "max_variance": (0, 14, "center"),
               "random": (0, 14, "center")}[m]
        ax.annotate(LABEL[m], (x, y), textcoords="offset points",
                    xytext=off[:2], ha=off[2], fontsize=8.5, color=INK2)
    ax.set_xlabel("mean acquisition time per round (s, log scale) — "
                  "lower is better", fontsize=10, color=INK2)
    ax.set_ylabel("mean AUC of endpoint JS divergence (nats) — lower is better",
                  fontsize=10, color=INK2)
    ax.set_title("Figure 4 · Accuracy versus computational cost", fontsize=12.5,
                 color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, "whiskers = 95% interval of the mean AUC. The "
            "bottom-left corner is best.", transform=ax.transAxes,
            fontsize=9, color=INK2)
    save(fig, "figure4_accuracy_vs_cost")


def main() -> int:
    a = json.loads((RESULTS / "final_analysis.json").read_text())
    fig1(a); fig2(a); fig3(a); fig4(a)
    print(f"wrote 4 figures (PNG + SVG) to {FIGS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
