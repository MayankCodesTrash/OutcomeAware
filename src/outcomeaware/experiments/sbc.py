"""Simulation-based calibration, done correctly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def randomized_rank(
    samples: np.ndarray, truth: float | np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Randomised rank of `truth` within `samples`, in [0, 1]."""
    s = np.atleast_2d(samples.T).T if samples.ndim == 1 else samples
    t = np.atleast_1d(truth)
    m = s.shape[0]
    below = (s < t[None, :]).sum(axis=0)
    equal = (s == t[None, :]).sum(axis=0)
    u = rng.random(t.shape[0])
    return (below + u * equal) / m


def naive_rank(samples: np.ndarray, truth: float | np.ndarray) -> np.ndarray:
    """Rank without tie handling, i.e. the naive statistic. For comparison."""
    s = np.atleast_2d(samples.T).T if samples.ndim == 1 else samples
    t = np.atleast_1d(truth)
    return (s < t[None, :]).mean(axis=0)


@dataclass
class UniformityResult:
    n: int
    mean: float
    sd: float
    ks_statistic: float
    ks_pvalue: float
    chisq_statistic: float
    chisq_pvalue: float
    n_bins: int
    histogram: list[int]
    mean_ci95: tuple[float, float]
    verdict: str

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["mean_ci95"] = list(self.mean_ci95)
        return d


def uniformity(ranks: np.ndarray, n_bins: int = 20) -> UniformityResult:
    """Formal uniformity diagnostics with uncertainty."""
    r = np.asarray(ranks, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 2:
        return UniformityResult(
            n=n, mean=float("nan"), sd=float("nan"), ks_statistic=float("nan"),
            ks_pvalue=float("nan"), chisq_statistic=float("nan"),
            chisq_pvalue=float("nan"), n_bins=n_bins, histogram=[],
            mean_ci95=(float("nan"), float("nan")), verdict="insufficient data",
        )
    ks = stats.kstest(r, "uniform")
    counts, _ = np.histogram(r, bins=n_bins, range=(0.0, 1.0))
    expected = n / n_bins
    chi = float(((counts - expected) ** 2 / expected).sum())
    chi_p = float(stats.chi2.sf(chi, df=n_bins - 1))

    mean = float(r.mean())
    sd = float(r.std(ddof=1))
    half = 1.96 * sd / np.sqrt(n)
    ci = (mean - half, mean + half)

    # Uniform(0,1) has mean 0.5, sd 0.2887.
    #
    # Two tests are applied, so the threshold is 0.01 (Bonferroni-style) to keep
    # the false-rejection rate near 5%; both p-values are reported.
    if ks.pvalue > 0.01 and chi_p > 0.01:
        verdict = "consistent with uniform"
    elif not (ci[0] <= 0.5 <= ci[1]):
        verdict = "biased (mean departs from 0.5)"
    elif sd > 0.30:
        verdict = "over-dispersed posterior (U-shaped ranks)"
    elif sd < 0.26:
        verdict = "under-dispersed posterior (central ranks)"
    else:
        verdict = "non-uniform, shape unclear"

    return UniformityResult(
        n=n, mean=mean, sd=sd,
        ks_statistic=float(ks.statistic), ks_pvalue=float(ks.pvalue),
        chisq_statistic=chi, chisq_pvalue=chi_p, n_bins=n_bins,
        histogram=[int(c) for c in counts], mean_ci95=ci, verdict=verdict,
    )


def expected_bin_band(n: int, n_bins: int, level: float = 0.99) -> tuple[float, float]:
    """Binomial band for a rank-histogram bin under uniformity."""
    p = 1.0 / n_bins
    lo = stats.binom.ppf((1 - level) / 2, n, p)
    hi = stats.binom.ppf(1 - (1 - level) / 2, n, p)
    return float(lo), float(hi)


def structural_zero_fraction(samples: np.ndarray, truth: np.ndarray) -> dict:
    """How much of the target set is exactly zero under truth and posterior."""
    truth_zero = truth == 0.0
    all_samples_zero = np.all(samples == 0.0, axis=0)
    return {
        "fraction_truth_zero": float(truth_zero.mean()),
        "fraction_all_samples_zero": float(all_samples_zero.mean()),
        "fraction_both_zero": float((truth_zero & all_samples_zero).mean()),
        "note": (
            "Targets where the truth and all posterior samples are zero agree "
            "perfectly, yet an un-randomised rank scores them 0. Their share "
            "bounds the artefact in the naive statistic."
        ),
    }
