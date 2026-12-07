"""Predictive accuracy, calibration and ordering metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, spearmanr

NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)


def regression_metrics(
    y_true: np.ndarray, mean: np.ndarray, var: np.ndarray
) -> dict:
    """RMSE, MAE, NLPD, Spearman and interval coverage."""
    y_true = np.asarray(y_true, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    err = mean - y_true
    sd = np.sqrt(var)
    z = err / sd

    out = {
        "n": int(y_true.size),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "nlpd": float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * z**2)),
        "spearman": float(spearmanr(y_true, mean).statistic)
        if y_true.size > 2
        else float("nan"),
        "pearson": float(np.corrcoef(y_true, mean)[0, 1]) if y_true.size > 2 else float("nan"),
        "mean_predicted_sd": float(sd.mean()),
        "rms_z": float(np.sqrt(np.mean(z**2))),
    }
    for level in NOMINAL_LEVELS:
        half = norm.ppf(0.5 + level / 2.0)
        out[f"coverage_{int(level * 100)}"] = float(np.mean(np.abs(z) <= half))
    return out


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Binary entropy in nats, safe at 0 and 1."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.zeros_like(p)
    m = (p > 0) & (p < 1)
    out[m] = -(p[m] * np.log(p[m]) + (1 - p[m]) * np.log1p(-p[m]))
    return out


def brier_score(p: np.ndarray, outcome: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    o = np.asarray(outcome, dtype=np.float64)
    return float(np.mean((p - o) ** 2))


def reliability_curve(
    p: np.ndarray, outcome: np.ndarray, n_bins: int = 10
) -> dict:
    """Binned reliability diagram data plus expected calibration error."""
    p = np.asarray(p, dtype=np.float64)
    o = np.asarray(outcome, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf, freq, w = float(p[m].mean()), float(o[m].mean()), float(m.mean())
        rows.append(
            {
                "bin_lo": float(edges[b]),
                "bin_hi": float(edges[b + 1]),
                "n": int(m.sum()),
                "mean_predicted": conf,
                "observed_frequency": freq,
            }
        )
        ece += w * abs(conf - freq)
    return {"bins": rows, "expected_calibration_error": float(ece)}


def difference_calibration(
    mean: np.ndarray, var: np.ndarray, true_diff: np.ndarray
) -> dict:
    """Calibration of pairwise fitness differences."""
    sd = np.sqrt(np.maximum(var, 1e-12))
    z = (mean - true_diff) / sd
    out = {
        "n": int(mean.size),
        "rmse": float(np.sqrt(np.mean((mean - true_diff) ** 2))),
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "mean_z": float(np.mean(z)),
    }
    for level in NOMINAL_LEVELS:
        half = norm.ppf(0.5 + level / 2.0)
        out[f"coverage_{int(level * 100)}"] = float(np.mean(np.abs(z) <= half))
    return out
