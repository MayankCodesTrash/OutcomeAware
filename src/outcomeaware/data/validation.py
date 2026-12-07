"""Data-quality audit and noise model for the measured landscape."""

from __future__ import annotations

import numpy as np
import pandas as pd

from outcomeaware.data.gb1 import (
    AA_ALPHABET,
    GB1_SEQ_LENGTH,
    GB1_WILD_TYPE,
    GB1Data,
)


def audit(data: GB1Data, inferred: pd.DataFrame | None = None) -> dict:
    """Full audit of the measured table."""
    seqs = data.sequences
    y = data.y
    y_var = data.y_var
    issues: list[str] = []

    per_position_alphabet = {}
    for pos in range(GB1_SEQ_LENGTH):
        chars = sorted({s[pos] for s in seqs})
        per_position_alphabet[pos] = "".join(chars)

    n_unique = int(np.unique(seqs).size)
    if n_unique != seqs.size:
        issues.append(f"{seqs.size - n_unique} duplicate sequence identifiers")

    n_nonfinite_y = int((~np.isfinite(y)).sum())
    n_nonfinite_var = int((~np.isfinite(y_var)).sum())
    n_nonpositive_var = int((y_var <= 0).sum())
    if n_nonfinite_y:
        issues.append(f"{n_nonfinite_y} non-finite fitness values")
    if n_nonfinite_var:
        issues.append(f"{n_nonfinite_var} non-finite variance values")
    if n_nonpositive_var:
        issues.append(
            f"{n_nonpositive_var} genotypes with non-positive measurement variance"
        )

    wt_idx = data.wild_type_index()
    wt_y = float(y[wt_idx])
    if abs(wt_y) > 1e-9:
        issues.append(
            f"wild type {GB1_WILD_TYPE} has y={wt_y:.6g}, expected 0 for a "
            "log-ratio referenced to wild type"
        )

    report: dict = {
        "rows": int(seqs.size),
        "unique_genotypes": n_unique,
        "duplicate_genotypes": int(seqs.size - n_unique),
        "sequence_length": GB1_SEQ_LENGTH,
        "declared_alphabet": "".join(AA_ALPHABET),
        "alphabet_size_observed_per_position": {
            str(k): len(v) for k, v in per_position_alphabet.items()
        },
        "complete_space_size": len(AA_ALPHABET) ** GB1_SEQ_LENGTH,
        "unmeasured_genotypes": len(AA_ALPHABET) ** GB1_SEQ_LENGTH - int(seqs.size),
        "coverage_fraction": float(seqs.size / len(AA_ALPHABET) ** GB1_SEQ_LENGTH),
        "missing_fitness_values": n_nonfinite_y,
        "nonfinite_variance_values": n_nonfinite_var,
        "nonpositive_variance_values": n_nonpositive_var,
        "measured_vs_imputed": {
            "measured_rows_used": int(seqs.size),
            "inferred_table_rows": None if inferred is None else int(inferred.shape[0]),
            "policy": (
                "Only the measured table (y, y_var) is used as ground truth. "
                "The inferred 20^4 landscape is loaded for comparison only."
            ),
        },
        "fitness_distribution": _describe(y),
        "variance_distribution": _describe(y_var),
        "measurement_sd_distribution": _describe(np.sqrt(y_var)),
        "wild_type": {
            "sequence": GB1_WILD_TYPE,
            "y": wt_y,
            "y_var": float(y_var[wt_idx]),
        },
        "fitness_scale": {
            "definition": "natural-log enrichment ratio relative to wild type VDGV",
            "transformation_applied": "none (y used as provided)",
            "rationale": (
                "y is already on a log scale, so differences are differences of "
                "log relative fitness, which is the natural argument for an "
                "adaptive-walk weight. Applying a further transform would change "
                "the implied selection model without improving interpretability."
            ),
        },
    }

    if data.counts is not None:
        c = data.counts
        n_missing_counts = int(c.isna().any(axis=1).sum())
        if n_missing_counts:
            issues.append(f"{n_missing_counts} genotypes missing read counts")
        inp = np.asarray(c["input"], dtype=np.float64)
        sel = np.asarray(c["selected"], dtype=np.float64)
        report["read_counts"] = {
            "genotypes_with_counts": int(seqs.size - n_missing_counts),
            "total_input_reads": int(np.nansum(inp)),
            "total_selected_reads": int(np.nansum(sel)),
            "input_reads": _describe(inp),
            "selected_reads": _describe(sel),
            "genotypes_with_zero_selected": int(np.nansum(sel == 0)),
            "genotypes_with_zero_input": int(np.nansum(inp == 0)),
        }
        report["noise_model_check"] = _check_counting_noise(inp, sel, y_var, wt_idx)
        if report["noise_model_check"]["median_ratio_to_delta_method"] is not None:
            r = report["noise_model_check"]["median_ratio_to_delta_method"]
            if not 0.3 < r < 3.0:
                issues.append(
                    "supplied y_var does not track the counting-statistics "
                    f"delta-method estimate (median ratio {r:.3g}); do not "
                    "reinterpret y_var without checking the source"
                )

    if inferred is not None:
        report["inferred_vs_measured"] = _compare_inferred(seqs, y, inferred)

    report["issues"] = issues
    report["issue_count"] = len(issues)
    return report


def _describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {"count": 0}
    q = np.percentile(finite, [0, 1, 25, 50, 75, 99, 100])
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "min": float(q[0]),
        "p1": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p99": float(q[5]),
        "max": float(q[6]),
    }


def _check_counting_noise(
    inp: np.ndarray, sel: np.ndarray, y_var: np.ndarray, wt_idx: int
) -> dict:
    """Compare supplied y_var with a delta-method counting-statistics estimate."""
    with np.errstate(divide="ignore", invalid="ignore"):
        est = 1.0 / sel + 1.0 / inp + 1.0 / sel[wt_idx] + 1.0 / inp[wt_idx]
    ok = np.isfinite(est) & np.isfinite(y_var) & (y_var > 0)
    if ok.sum() == 0:
        return {"median_ratio_to_delta_method": None}
    ratio = y_var[ok] / est[ok]
    return {
        "n_compared": int(ok.sum()),
        "median_ratio_to_delta_method": float(np.median(ratio)),
        "p25_ratio": float(np.percentile(ratio, 25)),
        "p75_ratio": float(np.percentile(ratio, 75)),
        "interpretation": (
            "ratio near 1 means the supplied y_var is consistent with Poisson "
            "counting noise propagated through the log ratio"
        ),
    }


def _compare_inferred(
    seqs: np.ndarray, y: np.ndarray, inferred: pd.DataFrame
) -> dict:
    """Quantify how far the inferred landscape moves measured values."""
    col = "y" if "y" in inferred.columns else inferred.columns[0]
    s = inferred[col].reindex(seqs)
    diff = np.asarray(s, dtype=np.float64) - y
    ok = np.isfinite(diff)
    return {
        "inferred_rows": int(inferred.shape[0]),
        "overlap_with_measured": int(ok.sum()),
        "imputed_only_genotypes": int(inferred.shape[0] - ok.sum()),
        "abs_difference_on_measured": _describe(np.abs(diff[ok])),
        "pearson_r": float(np.corrcoef(np.asarray(s)[ok], y[ok])[0, 1]),
        "warning": (
            "The inferred table differs from measurement even where measurement "
            "exists, so it is a smoothed reconstruction and cannot serve as "
            "ground truth."
        ),
    }


def resample_fitness(
    data: GB1Data, n: int, *, seed: int = 0
) -> np.ndarray:
    """Draw `n` replicate landscapes from the measurement-noise model."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt(np.clip(data.y_var, 0.0, None))
    return data.y[None, :] + rng.normal(size=(n, data.y.shape[0])) * sd[None, :]
