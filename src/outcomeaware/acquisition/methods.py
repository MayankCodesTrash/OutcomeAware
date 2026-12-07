"""The acquisition methods compared in the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from outcomeaware.acquisition.scoring import (
    TRAFFIC_EPS,
    entropy_sensitivity,
    exact_path_weighted_entropy_reduction,
    moment_matrix,
    score_candidates,
)

ACQUISITION_METHODS = (
    "random",
    "max_variance",
    "path_relevance",
    "path_weighted_entropy_reduction",
)

#: Published competitors. `psbax` is the faithful reading of the
#: PS-BAX target set; `psbax_path` is the labelled adaptation. See
#: `outcomeaware.acquisition.bax` for why the adaptation is needed.
BASELINE_METHODS = ("infobax", "psbax", "psbax_path")

#: Mechanism ablations. Not baselines: each one keeps
#: OutcomeAware-Path's machinery and changes only the edge weights.
CONTROL_METHODS = ("uniform_edge_weighting", "permuted_traffic", "frozen_traffic")

ALL_METHODS = ACQUISITION_METHODS + BASELINE_METHODS + CONTROL_METHODS

#: Candidates re-scored exactly after the linearised screen.
SHORTLIST = 100


@dataclass
class AcquisitionState:
    """Everything a method may legitimately look at."""

    base: object                  # fitted BayesianLinearFitness
    inflation: float
    sequences: np.ndarray
    candidates: np.ndarray        # unmeasured genotype indices
    phi_cand: np.ndarray
    obs_var_cand: np.ndarray
    dphi: np.ndarray | None       # (E, d) edge feature differences
    edge_mean: np.ndarray | None
    edge_var: np.ndarray | None
    edge_entropy: np.ndarray | None
    traffic: np.ndarray | None
    rng: np.random.Generator
    diagnostics: dict = field(default_factory=dict)
    #: Method-specific material the engine prepares (execution paths for
    #: InfoBAX, a sampled target set for PS-BAX, frozen weights for the
    #: controls). Kept here so every method still receives one state object
    #: and the leakage guard covers all of them identically.
    extras: dict = field(default_factory=dict)


def _argmax_stable(scores: np.ndarray) -> int:
    """argmax with ties broken by lowest index, for deterministic replay."""
    return int(np.flatnonzero(scores == scores.max())[0])


def select_random(st: AcquisitionState) -> tuple[int, dict]:
    pos = int(st.rng.integers(st.candidates.size))
    return pos, {"score": float("nan")}


def select_max_variance(st: AcquisitionState) -> tuple[int, dict]:
    from outcomeaware.acquisition.scoring import sigma_apply

    u = sigma_apply(st.base, st.phi_cand.T)
    var = np.einsum("ij,ji->i", st.phi_cand, u) * st.inflation
    pos = _argmax_stable(var)
    return pos, {"score": float(var[pos]), "score_max": float(var.max()),
                 "score_median": float(np.median(var))}


def select_path_relevance(st: AcquisitionState) -> tuple[int, dict]:
    moment = moment_matrix(st.dphi, st.traffic)
    scores = score_candidates(st.base, st.phi_cand, moment, st.obs_var_cand)
    pos = _argmax_stable(scores)
    return pos, {"score": float(scores[pos]), "score_max": float(scores.max()),
                 "score_median": float(np.median(scores)),
                 "n_active_edges": int((st.traffic > TRAFFIC_EPS).sum())}


def select_path_weighted_entropy_reduction(st: AcquisitionState) -> tuple[int, dict]:
    """Linearised screen over all candidates, exact re-scoring on the shortlist."""
    g = entropy_sensitivity(st.edge_mean, st.edge_var)
    omega = st.traffic * g
    moment = moment_matrix(st.dphi, omega)
    screen = score_candidates(st.base, st.phi_cand, moment, st.obs_var_cand)

    k = min(SHORTLIST, screen.size)
    shortlist = np.argsort(-screen)[:k]
    exact = exact_path_weighted_entropy_reduction(
        st.base,
        st.phi_cand[shortlist],
        st.dphi,
        st.edge_mean,
        st.edge_var,
        st.edge_entropy,
        st.traffic,
        st.obs_var_cand[shortlist],
        inflation=st.inflation,
    )
    pos = int(shortlist[_argmax_stable(exact)])
    return pos, {
        "score": float(exact.max()),
        "screen_score_at_choice": float(screen[pos]),
        "screen_argmax_is_exact_argmax": bool(pos == int(shortlist[0])),
        "shortlist_size": int(k),
        "n_active_edges": int((omega > TRAFFIC_EPS).sum()),
    }


# --------------------------------------------------------------- baselines
def select_infobax(st: AcquisitionState) -> tuple[int, dict]:
    """InfoBAX: expected information gain about the algorithm's execution."""
    from outcomeaware.acquisition.bax import infobax_scores

    phi_paths = st.extras["phi_paths"]
    scores = infobax_scores(st.base, st.inflation, st.phi_cand, phi_paths,
                            st.obs_var_cand)
    pos = _argmax_stable(scores)
    return pos, {
        "score": float(scores[pos]),
        "score_median": float(np.median(scores)),
        "n_execution_paths": len(phi_paths),
        "mean_path_size": float(np.mean([p.shape[0] for p in phi_paths])),
    }


def _psbax_common(st: AcquisitionState, key: str) -> tuple[int, dict]:
    """Shared PS-BAX selection: argmax posterior sd inside the sampled target."""
    from outcomeaware.acquisition.scoring import sigma_apply

    u = sigma_apply(st.base, st.phi_cand.T)
    var = np.einsum("ij,ji->i", st.phi_cand, u) * st.inflation

    target = st.extras[key]
    pos_of = {int(c): i for i, c in enumerate(st.candidates)}
    free = [pos_of[int(t)] for t in target if int(t) in pos_of]
    if not free:
        pos = _argmax_stable(var)
        return pos, {"score": float(var[pos]), "stalled": True,
                     "target_set_size": int(np.asarray(target).size),
                     "target_set_unmeasured": 0}
    free = np.asarray(free)
    best = free[_argmax_stable(var[free])]
    return int(best), {
        "score": float(var[best]), "stalled": False,
        "target_set_size": int(np.asarray(target).size),
        "target_set_unmeasured": int(free.size),
    }


def select_psbax(st: AcquisitionState) -> tuple[int, dict]:
    """PS-BAX, faithful target set: the reachable endpoints of one sample."""
    return _psbax_common(st, "psbax_target")


def select_psbax_path(st: AcquisitionState) -> tuple[int, dict]:
    """PS-BAX, adapted target set: the execution path of one sampled walk."""
    return _psbax_common(st, "psbax_path_target")


# ---------------------------------------------------------------- controls
def _weighted_path_score(st: AcquisitionState, omega: np.ndarray, name: str):
    moment = moment_matrix(st.dphi, omega)
    scores = score_candidates(st.base, st.phi_cand, moment, st.obs_var_cand)
    pos = _argmax_stable(scores)
    return pos, {"score": float(scores[pos]),
                 "score_median": float(np.median(scores)),
                 "weighting": name,
                 "n_active_edges": int((omega > TRAFFIC_EPS).sum())}


def select_uniform_edge_weighting(st: AcquisitionState) -> tuple[int, dict]:
    """Control A: OutcomeAware-Path machinery, uniform weights on every edge."""
    return _weighted_path_score(st, np.ones(st.dphi.shape[0]), "uniform")


def select_permuted_traffic(st: AcquisitionState) -> tuple[int, dict]:
    """Control B: the real traffic values, attached to the wrong edges."""
    perm = st.extras["traffic_permutation"]
    return _weighted_path_score(st, st.traffic[perm], "permuted")


def select_frozen_traffic(st: AcquisitionState) -> tuple[int, dict]:
    """Control C: traffic from the round-0 posterior, never recomputed."""
    return _weighted_path_score(st, st.extras["frozen_traffic"], "frozen")


_DISPATCH = {
    "random": select_random,
    "max_variance": select_max_variance,
    "path_relevance": select_path_relevance,
    "path_weighted_entropy_reduction": select_path_weighted_entropy_reduction,
    "infobax": select_infobax,
    "psbax": select_psbax,
    "psbax_path": select_psbax_path,
    "uniform_edge_weighting": select_uniform_edge_weighting,
    "permuted_traffic": select_permuted_traffic,
    "frozen_traffic": select_frozen_traffic,
}


def needs_traffic(method: str) -> bool:
    """Methods that need the per-round posterior edge traffic."""
    return method in ("path_relevance", "path_weighted_entropy_reduction",
                      "permuted_traffic")


def needs_edges(method: str) -> bool:
    """Methods that need the (E, d) edge feature-difference matrix."""
    return needs_traffic(method) or method in (
        "uniform_edge_weighting", "frozen_traffic")


def needs_execution_paths(method: str) -> bool:
    return method == "infobax"


def needs_posterior_sample(method: str) -> bool:
    return method in ("psbax", "psbax_path")


def build_method(name: str):
    if name not in _DISPATCH:
        raise ValueError(f"unknown acquisition method {name!r}")
    return _DISPATCH[name]
