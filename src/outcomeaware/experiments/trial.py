"""A single trial: observe, fit, predict fitness, orderings, endpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from outcomeaware.evolution.endpoints import endpoint_distribution, fitness_order
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph
from outcomeaware.experiments.endpoint_posterior import (
    endpoint_metrics,
    posterior_endpoints,
)
from outcomeaware.experiments.metrics import (
    binary_entropy,
    brier_score,
    difference_calibration,
    regression_metrics,
    reliability_curve,
)
from outcomeaware.experiments.protocol import HiddenBenchmark, Observations
from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec
from outcomeaware.models.features import FeatureEncoder


@dataclass
class TrialSpec:
    budget: int
    seed: int
    order: int
    noise_mode: str = "deposited"
    include_start: bool = False
    n_posterior_samples: int = 256


def edge_probabilities_chunked(
    model, sequences: np.ndarray, src: np.ndarray, dst: np.ndarray,
    *, delta: float = 0.0, chunk: int = 20000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beneficial-edge probabilities over all edges, in bounded memory."""
    n = src.shape[0]
    p = np.empty(n, dtype=np.float64)
    mean = np.empty(n, dtype=np.float64)
    var = np.empty(n, dtype=np.float64)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        u, v = sequences[src[lo:hi]], sequences[dst[lo:hi]]
        p[lo:hi] = model.probability_beneficial(u, v, delta=delta)
        m, s2 = model.predict_difference(u, v)
        mean[lo:hi], var[lo:hi] = m, s2
    return p, mean, var


def directed_edges(graph) -> tuple[np.ndarray, np.ndarray]:
    """(src, dst) over all directed candidate edges of the mutational graph."""
    src = np.repeat(np.arange(graph.sequences.shape[0], dtype=np.int64),
                    np.diff(graph.indptr))
    return src, graph.indices


def fit_model(
    bench: HiddenBenchmark,
    obs: Observations,
    order: int,
    cfg_model: dict,
) -> tuple[BayesianLinearFitness, PriorSpec, dict]:
    """Fit the Bayesian model, selecting prior scales by observed-data evidence."""
    enc = FeatureEncoder(bench.residues, order=order)
    init = PriorSpec(
        intercept_sd=cfg_model["intercept_sd"],
        main_sd=cfg_model["init_main_sd"],
        pairwise_sd=cfg_model["init_pairwise_sd"],
        extra_noise_sd=cfg_model["init_extra_noise_sd"],
    )
    model = BayesianLinearFitness(encoder=enc, prior=init)

    t0 = time.perf_counter()
    if cfg_model.get("hyperparameter_selection", "evidence") == "evidence":
        prior = model.fit_hyperparameters(
            obs.sequences,
            obs.values,
            obs.variances,
            init=init,
            optimise_extra_noise=cfg_model.get("optimise_extra_noise", True),
        )
    else:
        prior = init
    t_hyper = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.fit(obs.sequences, obs.values, obs.variances, prior=prior)
    t_fit = time.perf_counter() - t0

    log_ev = model.log_evidence(obs.sequences, obs.values, obs.variances, prior)
    return model, prior, {
        "hyperparameter_seconds": t_hyper,
        "fit_seconds": t_fit,
        "log_evidence": float(log_ev),
    }


def evaluate_fitness(
    bench: HiddenBenchmark, model: BayesianLinearFitness, obs: Observations
) -> dict:
    """Held-out fitness accuracy and calibration."""
    truth = bench.evaluation_view("evaluate_fitness: held-out accuracy")
    held = np.setdiff1d(np.arange(bench.n_nodes), obs.indices, assume_unique=False)
    seqs = truth["sequences"][held]
    y = truth["fitness"][held]
    yv = truth["fitness_var"][held]

    mean = model.predict_mean(seqs)
    var_latent = model.predict_variance(seqs)
    var_obs = model.predict_variance(
        seqs, include_observation_noise=True, y_var=yv
    )

    return {
        "n_held_out": int(held.size),
        "latent": regression_metrics(y, mean, var_latent),
        "observation_predictive": regression_metrics(y, mean, var_obs),
        "mean_measurement_sd_held_out": float(np.sqrt(yv).mean()),
    }


def evaluate_ordering(
    bench: HiddenBenchmark,
    model: BayesianLinearFitness,
    delta: float = 0.0,
) -> dict:
    """Beneficial-edge probability calibration against the reference landscape."""
    truth = bench.evaluation_view("evaluate_ordering: reference edge orientations")
    src, dst = directed_edges(bench.graph)
    p, mean_d, var_d = edge_probabilities_chunked(
        model, truth["sequences"], src, dst, delta=delta
    )
    actual = (truth["fitness"][dst] - truth["fitness"][src] > delta).astype(np.float64)
    true_d = truth["fitness"][dst] - truth["fitness"][src]
    ent = binary_entropy(p)

    # An edge can stay ambiguous because the true difference is genuinely tiny
    # relative to measurement noise. Separating those from edges that are
    # ambiguous merely for want of data is the distinction the project rests on.
    se_true = np.sqrt(truth["fitness_var"][src] + truth["fitness_var"][dst])
    near_neutral = np.abs(true_d) < 2.0 * se_true

    return {
        "n_directed_edges": int(src.size),
        "brier": brier_score(p, actual),
        "accuracy_at_half": float(np.mean((p > 0.5) == (actual > 0.5))),
        "mean_binary_entropy_nats": float(ent.mean()),
        "median_binary_entropy_nats": float(np.median(ent)),
        "fraction_edges_entropy_above_0p5": float(np.mean(ent > 0.5)),
        "reliability": reliability_curve(p, actual),
        "difference_calibration": difference_calibration(mean_d, var_d, true_d),
        "near_neutral_fraction": float(near_neutral.mean()),
        "mean_entropy_near_neutral": float(ent[near_neutral].mean())
        if near_neutral.any()
        else float("nan"),
        "mean_entropy_clear": float(ent[~near_neutral].mean())
        if (~near_neutral).any()
        else float("nan"),
        "brier_near_neutral": brier_score(p[near_neutral], actual[near_neutral])
        if near_neutral.any()
        else float("nan"),
        "brier_clear": brier_score(p[~near_neutral], actual[~near_neutral])
        if (~near_neutral).any()
        else float("nan"),
    }


def evaluate_endpoints(
    bench: HiddenBenchmark,
    model: BayesianLinearFitness,
    start: int,
    start_label: str,
    transition: TransitionModel,
    n_samples: int,
    *,
    seed: int,
    with_traffic: bool = False,
) -> tuple[dict, np.ndarray | None]:
    """Posterior-predictive endpoint distribution versus the reference."""
    t0 = time.perf_counter()
    landscapes = model.sample_joint(bench.sequences, n_samples, seed=seed)
    t_sample = time.perf_counter() - t0

    t0 = time.perf_counter()
    post, traffic = posterior_endpoints(
        landscapes,
        bench.graph,
        start,
        transition,
        fitness_var=bench.fitness_var if transition.delta_sigma > 0 else None,
        with_traffic=with_traffic,
    )
    t_endpoints = time.perf_counter() - t0

    truth = bench.evaluation_view(f"evaluate_endpoints: reference for {start_label}")
    ref = truth["reference_endpoints"][start_label]
    m = endpoint_metrics(post, ref)
    m.update(
        {
            "start_label": start_label,
            "start_node": int(start),
            "n_posterior_samples": int(n_samples),
            "sample_seconds": t_sample,
            "endpoint_seconds": t_endpoints,
        }
    )
    return m, traffic


def prior_predictive_endpoints(
    bench: HiddenBenchmark,
    start: int,
    start_label: str,
    transition: TransitionModel,
    n_samples: int,
    *,
    order: int,
    cfg_model: dict,
    seed: int,
) -> dict:
    """Endpoint prediction from the prior alone: the zero-observation baseline.

    Any claim that endpoint prediction improves with data has to beat this.
    """
    enc = FeatureEncoder(bench.residues, order=order)
    prior = PriorSpec(
        intercept_sd=cfg_model["intercept_sd"],
        main_sd=cfg_model["init_main_sd"],
        pairwise_sd=cfg_model["init_pairwise_sd"],
        extra_noise_sd=cfg_model["init_extra_noise_sd"],
    )
    rng = np.random.default_rng(seed)
    sd = np.empty(enc.dimension)
    blocks = enc.block_slices()
    sd[blocks["intercept"]] = prior.intercept_sd
    sd[blocks["main"]] = prior.main_sd
    if "pairwise" in blocks:
        sd[blocks["pairwise"]] = prior.pairwise_sd
    theta = rng.standard_normal((n_samples, enc.dimension)) * sd
    landscapes = theta @ enc.transform(bench.sequences).T

    post, _ = posterior_endpoints(landscapes, bench.graph, start, transition)
    truth = bench.evaluation_view("prior_predictive baseline")
    return endpoint_metrics(post, truth["reference_endpoints"][start_label])


def reference_endpoint(
    bench: HiddenBenchmark, start: int, transition: TransitionModel
) -> dict[int, float]:
    """Recompute the reference distribution under an arbitrary rule."""
    truth = bench.evaluation_view("reference_endpoint recomputation")
    bg = build_beneficial_graph(
        bench.graph, truth["fitness"], transition, fitness_var=truth["fitness_var"]
    )
    return endpoint_distribution(bg, start, order=fitness_order(bg))
