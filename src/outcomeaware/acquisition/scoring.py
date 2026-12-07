"""Candidate scoring for sequential acquisition, restructured to be affordable."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm

from outcomeaware.experiments.metrics import binary_entropy

#: Below this traffic an edge is ignored when building the moment matrix. The
#: cost of M is linear in the number of retained edges, and edges a walk never
#: traverses contribute nothing to a path-weighted score.
TRAFFIC_EPS = 1e-9


def sigma_apply(base, x: np.ndarray) -> np.ndarray:
    """Sigma @ x without forming Sigma (Sigma = A^-1 with A = L L^T)."""
    chol, lower = base._chol
    y = solve_triangular(chol, x, lower=lower, check_finite=False)
    return solve_triangular(chol, y, lower=lower, trans="T", check_finite=False)


@dataclass
class EdgeWeights:
    """Per-edge weights omega_e, plus what they mean."""

    weights: np.ndarray
    name: str
    n_active: int

    @property
    def active(self) -> np.ndarray:
        return self.weights > TRAFFIC_EPS


def entropy_sensitivity(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """dH/d(var) for the binary ordering entropy of each edge, >= 0."""
    sd = np.sqrt(np.maximum(var, 1e-300))
    z = mean / sd
    p = norm.cdf(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        dh_dp = np.log(np.clip(1.0 - p, 1e-300, None)) - np.log(np.clip(p, 1e-300, None))
    dp_dvar = norm.pdf(z) * (-mean / (2.0 * sd**3))
    g = dh_dp * dp_dvar
    return np.maximum(np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def moment_matrix(
    dphi: np.ndarray, omega: np.ndarray, *, chunk: int = 20000
) -> np.ndarray:
    """M = sum_e omega_e dphi_e dphi_e^T, accumulated in bounded memory."""
    d = dphi.shape[1]
    m = np.zeros((d, d), dtype=np.float64)
    active = np.flatnonzero(omega > TRAFFIC_EPS)
    for lo in range(0, active.size, chunk):
        idx = active[lo : lo + chunk]
        block = dphi[idx]
        m += block.T @ (block * omega[idx][:, None])
    return m


def score_candidates(
    base,
    phi_cand: np.ndarray,
    moment: np.ndarray,
    obs_var: np.ndarray,
) -> np.ndarray:
    """score(c) = (u_c^T M u_c) / (phi_c^T u_c + s_c^2), vectorised over c."""
    u = sigma_apply(base, phi_cand.T)                 # (d, C)
    num = np.einsum("ij,ij->j", u, moment @ u)        # (C,)
    den = np.einsum("ij,ji->i", phi_cand, u) + obs_var
    return num / np.maximum(den, 1e-300)


def exact_path_weighted_entropy_reduction(
    base,
    phi_cand: np.ndarray,
    dphi: np.ndarray,
    edge_mean: np.ndarray,
    edge_var: np.ndarray,
    edge_entropy: np.ndarray,
    traffic: np.ndarray,
    obs_var: np.ndarray,
    *,
    edge_subset: np.ndarray | None = None,
    inflation: float = 1.0,
) -> np.ndarray:
    """Exact sum_e traffic_e * (H_e - H_e after measuring c)."""
    idx = (
        np.flatnonzero(traffic > TRAFFIC_EPS) if edge_subset is None else edge_subset
    )
    d_sub = dphi[idx]
    # `edge_var` is scaled by the model's covariance factor, so the reduction
    # subtracted from it must use the same covariance (a no-op when the factor
    # is 1.0).
    sig_c = sigma_apply(base, phi_cand.T) * inflation             # (d, C)
    den = np.einsum("ij,ji->i", phi_cand, sig_c) + obs_var        # (C,)
    cross = d_sub @ sig_c                                         # (E', C)
    red = cross**2 / den[None, :]

    var_after = np.maximum(edge_var[idx][:, None] - red, 1e-300)
    h_after = binary_entropy(norm.cdf(edge_mean[idx][:, None] / np.sqrt(var_after)))
    drop = np.maximum(edge_entropy[idx][:, None] - h_after, 0.0)
    return (traffic[idx][:, None] * drop).sum(axis=0)


def validate_screen(
    screen_scores: np.ndarray, exact_scores: np.ndarray, shortlist: np.ndarray
) -> dict:
    """Did the linearised screen keep the exact winner?

    Reported per round so the approximation is audited rather than assumed.
    """
    exact_best_in_shortlist = int(shortlist[int(np.argmax(exact_scores))])
    screen_best = int(shortlist[int(np.argmax(screen_scores[shortlist]))]) if screen_scores.size else -1
    return {
        "screen_argmax_equals_exact_argmax": bool(exact_best_in_shortlist == screen_best),
        "shortlist_size": int(shortlist.size),
    }
