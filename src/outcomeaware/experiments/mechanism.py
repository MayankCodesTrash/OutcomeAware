"""does path-relevant, resolvable ordering uncertainty carry signal?"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm, spearmanr

from outcomeaware.experiments.metrics import binary_entropy
from outcomeaware.models.bayeslin import BayesianLinearFitness


def _sigma_apply(model: BayesianLinearFitness, x: np.ndarray) -> np.ndarray:
    """Sigma @ x without forming Sigma (Sigma = A^-1, A = L L^T)."""
    l, lower = model._chol
    y = solve_triangular(l, x, lower=lower, check_finite=False)
    return solve_triangular(l, y, lower=lower, trans="T", check_finite=False)


def variance_reduction(
    model: BayesianLinearFitness,
    diff_features: np.ndarray,
    candidate_features: np.ndarray,
    obs_var: np.ndarray,
) -> np.ndarray:
    """(E, C) reduction in Var[d_e] from observing each candidate."""
    sig_c = _sigma_apply(model, candidate_features.T)        # (d, C)
    denom = np.einsum("ij,ji->i", candidate_features, sig_c) + obs_var  # (C,)
    cross = diff_features @ sig_c                            # (E, C)
    return cross**2 / denom[None, :]


def edge_features(model: BayesianLinearFitness, u_seq, v_seq) -> np.ndarray:
    return model.encoder.transform(np.asarray(v_seq)) - model.encoder.transform(
        np.asarray(u_seq)
    )


def ordering_uncertainty(
    model: BayesianLinearFitness, u_seq, v_seq, *, delta: float = 0.0
) -> dict:
    """Posterior ordering statistics for a set of edges."""
    mean, var = model.predict_difference(u_seq, v_seq)
    sd = np.sqrt(np.maximum(var, 1e-300))
    p = norm.cdf((mean - delta) / sd)
    return {"mean": mean, "var": var, "sd": sd, "p_beneficial": p,
            "entropy": binary_entropy(p)}


def resolvable_entropy(
    model: BayesianLinearFitness,
    u_seq,
    v_seq,
    obs_var_u: np.ndarray,
    obs_var_v: np.ndarray,
) -> dict:
    """Split each edge's ordering entropy into resolvable and residual parts."""
    dphi = edge_features(model, u_seq, v_seq)
    phi_u = model.encoder.transform(np.asarray(u_seq))
    phi_v = model.encoder.transform(np.asarray(v_seq))
    mean, var = model.predict_difference(u_seq, v_seq)

    resid = var.copy()
    for phi_w, s2 in ((phi_u, obs_var_u), (phi_v, obs_var_v)):
        sig_w = _sigma_apply(model, phi_w.T)                   # (d, E)
        denom = np.einsum("ij,ji->i", phi_w, sig_w) + s2
        cross = np.einsum("ij,ji->i", dphi, sig_w)
        resid = np.maximum(resid - cross**2 / denom, 0.0)

    sd_now = np.sqrt(np.maximum(var, 1e-300))
    sd_res = np.sqrt(np.maximum(resid, 1e-300))
    h_now = binary_entropy(norm.cdf(mean / sd_now))
    h_res = binary_entropy(norm.cdf(mean / sd_res))
    return {
        "entropy_now": h_now,
        "entropy_residual": h_res,
        "entropy_resolvable": np.maximum(h_now - h_res, 0.0),
        "var_now": var,
        "var_residual": resid,
    }


def candidate_scores(
    model: BayesianLinearFitness,
    sequences: np.ndarray,
    candidates: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    traffic: np.ndarray,
    obs_var: np.ndarray,
    *,
    edge_subset: np.ndarray | None = None,
) -> dict:
    """Score candidate genotypes by three competing diagnostics."""
    cand_seq = sequences[candidates]
    phi_c = model.encoder.transform(cand_seq)
    e_idx = np.arange(src.size) if edge_subset is None else edge_subset
    dphi = edge_features(model, sequences[src[e_idx]], sequences[dst[e_idx]])

    red = variance_reduction(model, dphi, phi_c, obs_var)      # (E, C)
    w = traffic[e_idx]
    return {
        "candidates": candidates,
        "plain_variance": model.predict_variance(cand_seq),
        "ordering_reduction": red.sum(axis=0),
        "path_weighted": (w[:, None] * red).sum(axis=0),
        "edge_index": e_idx,
    }


def compare_scores_to_truth(scores: dict, realised: np.ndarray) -> dict:
    """Rank correlation of each diagnostic with the realised effect."""
    out = {}
    for key in ("plain_variance", "ordering_reduction", "path_weighted"):
        s = np.asarray(scores[key], dtype=np.float64)
        ok = np.isfinite(s) & np.isfinite(realised)
        if ok.sum() < 3 or np.ptp(s[ok]) == 0 or np.ptp(realised[ok]) == 0:
            out[key] = float("nan")
        else:
            out[key] = float(spearmanr(s[ok], realised[ok]).statistic)
    return out


def traffic_vs_entropy(
    traffic: np.ndarray, entropy: np.ndarray, resolvable: np.ndarray, n_bins: int = 5
) -> dict:
    """Is uncertainty concentrated on high-traffic edges, and is it resolvable?"""
    t = np.asarray(traffic, dtype=np.float64)
    pos = t > 0
    out = {
        "fraction_edges_with_traffic": float(pos.mean()),
        "mean_entropy_all_edges": float(np.mean(entropy)),
        "mean_entropy_traffic_edges": float(np.mean(entropy[pos])) if pos.any() else float("nan"),
        "mean_entropy_zero_traffic": float(np.mean(entropy[~pos])) if (~pos).any() else float("nan"),
        "mean_resolvable_traffic_edges": float(np.mean(resolvable[pos])) if pos.any() else float("nan"),
        "mean_resolvable_zero_traffic": float(np.mean(resolvable[~pos])) if (~pos).any() else float("nan"),
        "spearman_traffic_entropy": float(spearmanr(t, entropy).statistic)
        if np.ptp(t) > 0
        else float("nan"),
        "spearman_traffic_resolvable": float(spearmanr(t, resolvable).statistic)
        if np.ptp(t) > 0
        else float("nan"),
    }
    if pos.any():
        q = np.quantile(t[pos], np.linspace(0, 1, n_bins + 1))
        rows = []
        for b in range(n_bins):
            m = pos & (t >= q[b]) & (t <= q[b + 1] if b == n_bins - 1 else t < q[b + 1])
            if m.sum() == 0:
                continue
            rows.append(
                {
                    "bin": b,
                    "traffic_lo": float(q[b]),
                    "traffic_hi": float(q[b + 1]),
                    "n_edges": int(m.sum()),
                    "mean_entropy": float(entropy[m].mean()),
                    "mean_resolvable": float(resolvable[m].mean()),
                    "resolvable_fraction": float(
                        resolvable[m].sum() / max(entropy[m].sum(), 1e-12)
                    ),
                }
            )
        out["traffic_bins"] = rows
    return out
