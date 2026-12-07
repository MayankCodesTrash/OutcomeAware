"""Posterior-predictive evolutionary endpoint distributions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from outcomeaware.data.graph import MutationalGraph
from outcomeaware.evolution.endpoints import (
    endpoint_distribution,
    endpoint_distribution_and_traffic,
    fitness_order,
    jensen_shannon,
    total_variation,
)
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph


@dataclass
class EndpointPosterior:
    """Posterior-predictive endpoint distribution and its sample spread."""

    mean: dict[int, float]
    per_sample: list[dict[int, float]]
    n_samples: int

    def support(self) -> list[int]:
        return sorted(self.mean)

    def as_dense(self, support: list[int]) -> np.ndarray:
        v = np.zeros(len(support), dtype=np.float64)
        pos = {e: i for i, e in enumerate(support)}
        for e, p in self.mean.items():
            if e in pos:
                v[pos[e]] = p
        return v

    def sample_matrix(self, support: list[int]) -> np.ndarray:
        """(M, |support|) per-sample endpoint distributions."""
        pos = {e: i for i, e in enumerate(support)}
        out = np.zeros((self.n_samples, len(support)), dtype=np.float64)
        for m, d in enumerate(self.per_sample):
            for e, p in d.items():
                j = pos.get(e)
                if j is not None:
                    out[m, j] = p
        return out

    def entropy(self) -> float:
        p = np.fromiter((v for v in self.mean.values() if v > 0), dtype=np.float64)
        return float(max(0.0, -(p * np.log(p)).sum()))

    def top_endpoint(self) -> int | None:
        if not self.mean:
            return None
        return max(self.mean.items(), key=lambda kv: kv[1])[0]


def posterior_endpoints(
    landscapes: np.ndarray,
    graph: MutationalGraph,
    start: int,
    model: TransitionModel,
    *,
    fitness_var: np.ndarray | None = None,
    with_traffic: bool = False,
) -> tuple[EndpointPosterior, np.ndarray | None]:
    """Apply the frozen transition rule and exact DP to each sampled landscape."""
    m_total = landscapes.shape[0]
    per_sample: list[dict[int, float]] = []
    acc: dict[int, float] = {}

    traffic_acc = (
        np.zeros(graph.indices.shape[0], dtype=np.float64) if with_traffic else None
    )

    for mi in range(m_total):
        f = landscapes[mi]
        bg = build_beneficial_graph(graph, f, model, fitness_var=fitness_var)
        order = fitness_order(bg)
        if with_traffic:
            q, traffic = endpoint_distribution_and_traffic(bg, start, order=order)
            # The beneficial graph is a mask of the parent's directed edge list
            # in the same order, so its edges scatter back by index. The former
            # per-edge dict lookup cost ~7M Python iterations per call.
            if bg.parent_edge_index is None:
                raise RuntimeError(
                    "beneficial graph lacks parent_edge_index; rebuild it with "
                    "build_beneficial_graph"
                )
            traffic_acc[bg.parent_edge_index] += traffic
        else:
            q = endpoint_distribution(bg, start, order=order)
        per_sample.append(q)
        for e, p in q.items():
            acc[e] = acc.get(e, 0.0) + p

    mean = {e: p / m_total for e, p in acc.items()}
    if with_traffic:
        traffic_acc /= m_total
    return EndpointPosterior(mean=mean, per_sample=per_sample, n_samples=m_total), traffic_acc


def union_support(
    prediction: EndpointPosterior, reference: dict[int, float]
) -> list[int]:
    """Shared index built from the prediction's own support plus the reference."""
    return sorted(set(prediction.mean) | set(reference))


def endpoint_metrics(
    prediction: EndpointPosterior, reference: dict[int, float]
) -> dict:
    """Compare a posterior-predictive endpoint distribution with the reference."""
    sup = union_support(prediction, reference)
    p = prediction.as_dense(sup)
    q = np.zeros(len(sup), dtype=np.float64)
    pos = {e: i for i, e in enumerate(sup)}
    for e, v in reference.items():
        q[pos[e]] = v

    ref_top = max(reference.items(), key=lambda kv: kv[1])[0] if reference else None
    pred_top = prediction.top_endpoint()

    samples = prediction.sample_matrix(sup)
    return {
        "jensen_shannon_nats": jensen_shannon(p, q),
        "total_variation": total_variation(p, q),
        "prob_on_reference_top_endpoint": float(p[pos[ref_top]]) if ref_top is not None else float("nan"),
        "reference_top_endpoint": int(ref_top) if ref_top is not None else None,
        "predicted_top_endpoint": int(pred_top) if pred_top is not None else None,
        "top_endpoint_correct": bool(ref_top is not None and pred_top == ref_top),
        "support_size_prediction": int(len(prediction.mean)),
        "support_size_reference": int(len(reference)),
        "support_size_union": int(len(sup)),
        "posterior_endpoint_entropy_nats": prediction.entropy(),
        "reference_entropy_nats": float(
            max(0.0, -sum(v * np.log(v) for v in reference.values() if v > 0))
        ),
        # Spread across posterior samples: how much the endpoint distribution
        # itself varies, i.e. the model's own uncertainty about the outcome.
        "mean_sample_js_to_posterior_mean": float(
            np.mean([jensen_shannon(samples[m], p) for m in range(samples.shape[0])])
        ),
        "endpoint_prob_sd_mean": float(samples.std(axis=0, ddof=1).mean())
        if samples.shape[0] > 1
        else 0.0,
    }


def mc_convergence(
    landscapes: np.ndarray,
    graph: MutationalGraph,
    start: int,
    model: TransitionModel,
    sample_counts: tuple[int, ...],
    reference: dict[int, float],
) -> list[dict]:
    """Endpoint metrics as a function of the number of posterior samples."""
    out = []
    full, _ = posterior_endpoints(landscapes, graph, start, model)
    for m in sample_counts:
        if m > landscapes.shape[0]:
            continue
        sub = EndpointPosterior(
            mean=_average(full.per_sample[:m]),
            per_sample=full.per_sample[:m],
            n_samples=m,
        )
        metrics = endpoint_metrics(sub, reference)
        sup = union_support(sub, full.mean)
        drift = jensen_shannon(sub.as_dense(sup), full.as_dense(sup))
        metrics.update({"n_samples": m, "js_to_full_sample_estimate": drift})
        out.append(metrics)
    return out


def _average(dists: list[dict[int, float]]) -> dict[int, float]:
    acc: dict[int, float] = {}
    for d in dists:
        for e, p in d.items():
            acc[e] = acc.get(e, 0.0) + p
    n = max(len(dists), 1)
    return {e: p / n for e, p in acc.items()}
