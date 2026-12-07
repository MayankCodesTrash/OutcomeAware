"""Sequential acquisition engine shared by every method."""

from __future__ import annotations

import hashlib
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from outcomeaware.acquisition.methods import (
    AcquisitionState,
    build_method,
    needs_edges,
    needs_traffic,
    needs_execution_paths,
    needs_posterior_sample,
)
from outcomeaware.acquisition.bax import (  # noqa: E402
    psbax_endpoint_support,
    sample_execution_paths,
    walk_execution_path,
)
from outcomeaware.evolution.endpoints import (
    endpoint_distribution,
    endpoint_distribution_and_traffic,
    fitness_order,
)
from outcomeaware.evolution.transitions import TransitionModel, build_beneficial_graph
from outcomeaware.experiments.endpoint_posterior import (
    endpoint_metrics,
    posterior_endpoints,
)
from outcomeaware.experiments.metrics import binary_entropy
from outcomeaware.experiments.trial import directed_edges
from outcomeaware.models.bayeslin import BayesianLinearFitness
from outcomeaware.models.registry import build_model


@dataclass
class SequentialConfig:
    budget: int
    n_rounds: int
    seed: int
    method: str
    model_name: str = "calibrated_pairwise"
    n_eval_samples: int = 256
    n_traffic_samples: int = 256
    #: Execution paths sampled per round by InfoBAX (its Monte Carlo budget).
    n_execution_paths: int = 20
    eval_every: int = 1
    refit_hyperparameters_each_round: bool = False
    #: Candidate measurement noise: "common" (one level estimated from the
    #: observed data; the only prospectively realisable choice, and the default)
    #: or "oracle" (true per-candidate variance, a fitness proxy; legacy only).
    candidate_noise: str = "common"
    #: Posterior used throughout: "coherent_uninflated" (default; one conjugate
    #: Gaussian read by sampling, prediction and acquisition alike) or
    #: "calibrated_incoherent" (legacy; inflation applied at readout only).
    posterior_mode: str = "coherent_uninflated"


@dataclass
class FrozenModel:
    """Conjugate posterior with frozen prior and frozen variance inflation."""

    base: BayesianLinearFitness
    inflation: float
    prior: object

    def refit(self, sequences, values, variances) -> "FrozenModel":
        self.base.fit(sequences, values, variances, prior=self.prior)
        return self

    def predict_variance(self, sequences):
        return self.base.predict_variance(sequences) * self.inflation

    def sample_joint(self, sequences, n, *, seed=0):
        draws = self.base.sample_joint(sequences, n, seed=seed)
        mu = self.base.predict_mean(sequences)
        return mu[None, :] + (draws - mu[None, :]) * np.sqrt(self.inflation)

    def predict_difference(self, u, v):
        mean, var = self.base.predict_difference(u, v)
        return mean, var * self.inflation


#: Cache of fitted hyperparameters per observation set (the ~10 s marginal-
#: likelihood search is shared across paired arms). Only the immutable
#: (encoder, prior, inflation) triple is cached, never the model, which
#: `refit` mutates in place.
_HYPER_CACHE: dict = {}


def clear_hyperparameter_cache() -> None:
    _HYPER_CACHE.clear()


def fit_frozen_model(bench, obs, model_name: str, cfg_model: dict,
                     posterior_mode: str = "coherent_uninflated") -> FrozenModel:
    """Fit hyperparameters once, on the initial observations."""
    if posterior_mode not in ("coherent_uninflated", "calibrated_incoherent"):
        raise ValueError(f"unknown posterior_mode {posterior_mode!r}")

    seqs = np.asarray(obs.sequences)
    vals = np.asarray(obs.values, dtype=float)
    vars_ = np.asarray(obs.variances, dtype=float)
    key = (model_name, posterior_mode, cfg_model.get("name"),
           hashlib.sha256(
               seqs.astype("U").tobytes() + vals.tobytes() + vars_.tobytes()
           ).hexdigest())
    hit = _HYPER_CACHE.get(key)
    if hit is not None:
        encoder, prior, inflation = hit
        model = BayesianLinearFitness(encoder=encoder, prior=prior).fit(
            seqs, vals, vars_
        )
        return FrozenModel(model, inflation, prior)

    adapter = build_model(model_name, bench.residues, cfg_model).fit(
        obs.sequences, obs.values, obs.variances
    )
    if hasattr(adapter, "base"):                       # calibrated_pairwise
        inflation = (1.0 if posterior_mode == "coherent_uninflated"
                     else adapter.inflation)
        _HYPER_CACHE[key] = (adapter.base.model.encoder, adapter.base.prior,
                             inflation)
        return FrozenModel(adapter.base.model, inflation, adapter.base.prior)
    _HYPER_CACHE[key] = (adapter.model.encoder, adapter.prior, 1.0)
    return FrozenModel(adapter.model, 1.0, adapter.prior)


def _edge_state(model: FrozenModel, dphi: np.ndarray, active: np.ndarray, n_edges: int):
    """Posterior mean/variance/entropy on the ACTIVE edges only."""
    from scipy.stats import norm

    from outcomeaware.acquisition.scoring import sigma_apply

    mean = np.zeros(n_edges)
    var = np.zeros(n_edges)
    ent = np.zeros(n_edges)
    if active.size:
        d_act = dphi[active]
        mean[active] = d_act @ model.base.parameter_mean
        u = sigma_apply(model.base, d_act.T)
        var[active] = np.einsum("ij,ji->i", d_act, u) * model.inflation
        ent[active] = binary_entropy(
            norm.cdf(mean[active] / np.sqrt(np.maximum(var[active], 1e-300)))
        )
    return mean, var, ent


def run_sequential(bench, cfg: SequentialConfig, cfg_model: dict,
                   rule: TransitionModel, start: int, reference: dict) -> dict:
    """Run one (method, budget, seed) arm and record the full trajectory."""
    t_start = time.time()
    idx = bench.sample_indices(cfg.budget, seed=cfg.seed)
    obs = bench.reveal(idx, noise_mode="deposited")

    observed_idx = list(map(int, idx))
    observed_seq = list(obs.sequences)
    observed_val = list(map(float, obs.values))
    observed_var = list(map(float, obs.variances))

    t0 = time.time()
    model = fit_frozen_model(bench, obs, cfg.model_name, cfg_model,
                             cfg.posterior_mode)
    t_initial_fit = time.time() - t0

    src, dst = directed_edges(bench.graph)
    dphi = None
    if needs_edges(cfg.method):
        dphi = model.base.encoder.transform(
            bench.sequences[dst]
        ) - model.base.encoder.transform(bench.sequences[src])

    select = build_method(cfg.method)
    # crc32, not hash(): Python randomises string hashing per process unless
    # PYTHONHASHSEED is fixed, so hash(cfg.method) silently made every arm that
    # consumes this stream (only `random`, in practice) irreproducible across
    # processes while leaving the deterministic methods looking fine.
    rng = np.random.default_rng(cfg.seed * 7_919 + zlib.crc32(cfg.method.encode()) % 10_000)

    frozen_traffic = None
    history, picks = [], []
    t_acq_total = t_fit_total = t_eval_total = 0.0

    for rnd in range(cfg.n_rounds + 1):
        # ---- evaluation (uses the hidden reference; never feeds selection) ---
        t0 = time.time()
        # Common random numbers: the sample seed depends on (seed, round) only,
        # so every method is evaluated on the same posterior draws.
        landscapes = model.sample_joint(
            bench.sequences, cfg.n_eval_samples, seed=10_000 + 31 * cfg.seed + rnd
        )
        post, _ = posterior_endpoints(landscapes, bench.graph, start, rule)
        m = endpoint_metrics(post, reference)
        t_eval = time.time() - t0
        t_eval_total += t_eval

        history.append({
            "round": rnd,
            "n_observed": len(observed_idx),
            "jensen_shannon_nats": m["jensen_shannon_nats"],
            "total_variation": m["total_variation"],
            "prob_on_reference_top_endpoint": m["prob_on_reference_top_endpoint"],
            "top_endpoint_correct": m["top_endpoint_correct"],
            "support_size_prediction": m["support_size_prediction"],
            "eval_seconds": t_eval,
        })
        if rnd == cfg.n_rounds:
            break

        # ---- acquisition (leakage-guarded) ---------------------------------
        t0 = time.time()
        candidates = np.setdiff1d(np.arange(bench.n_nodes), np.array(observed_idx))
        phi_cand = model.base.encoder.transform(bench.sequences[candidates])

        traffic = edge_mean = edge_var = edge_ent = None
        if cfg.method in ("uniform_edge_weighting", "frozen_traffic"):
            pass  # weights do not depend on this round's posterior traffic
        elif needs_traffic(cfg.method):
            tl = model.sample_joint(
                bench.sequences, cfg.n_traffic_samples,
                seed=50_000 + 31 * cfg.seed + rnd,
            )
            _, traffic = posterior_endpoints(
                tl, bench.graph, start, rule, with_traffic=True
            )
            active = np.flatnonzero(traffic > 1e-9)
            edge_mean, edge_var, edge_ent = _edge_state(
                model, dphi, active, traffic.size
            )

        # Prospective candidate noise. "common" uses the mean of the variances
        # actually observed so far -- available without measuring anything new.
        if cfg.candidate_noise == "common":
            obs_var_cand = np.full(candidates.size, float(np.mean(observed_var)))
        elif cfg.candidate_noise == "oracle":
            obs_var_cand = bench.fitness_var[candidates]
        else:
            raise ValueError(f"unknown candidate_noise {cfg.candidate_noise!r}")

        # ---- method-specific material (still before the leakage guard) -----
        extras: dict = {}
        if needs_execution_paths(cfg.method):
            paths = sample_execution_paths(
                model, bench, start, rule, cfg.n_execution_paths,
                seed=70_000 + 31 * cfg.seed + rnd,
            )
            extras["phi_paths"] = [
                model.base.encoder.transform(bench.sequences[p["queried"]])
                for p in paths
            ]
            extras["path_sizes"] = [int(p["queried"].size) for p in paths]
        if needs_posterior_sample(cfg.method):
            draw = model.sample_joint(
                bench.sequences, 1, seed=80_000 + 31 * cfg.seed + rnd
            )[0]
            if cfg.method == "psbax":
                extras["psbax_target"] = psbax_endpoint_support(
                    bench, draw, start, rule
                )
            else:
                bg_draw = build_beneficial_graph(bench.graph, draw, rule)
                extras["psbax_path_target"] = walk_execution_path(
                    bench.graph, bg_draw, start,
                    np.random.default_rng(90_000 + 31 * cfg.seed + rnd),
                )["queried"]
        if cfg.method == "permuted_traffic":
            # Seeded per (seed, round) so the permutation replays exactly.
            perm_rng = np.random.default_rng(60_000 + 31 * cfg.seed + rnd)
            extras["traffic_permutation"] = perm_rng.permutation(traffic.size)
        if cfg.method == "frozen_traffic":
            if frozen_traffic is None:
                tl = model.sample_joint(
                    bench.sequences, cfg.n_traffic_samples,
                    seed=50_000 + 31 * cfg.seed + 0,
                )
                _, frozen_traffic = posterior_endpoints(
                    tl, bench.graph, start, rule, with_traffic=True
                )
            extras["frozen_traffic"] = frozen_traffic

        bench.reset_evaluation_log()
        state = AcquisitionState(
            base=model.base, inflation=model.inflation, sequences=bench.sequences,
            candidates=candidates, phi_cand=phi_cand,
            obs_var_cand=obs_var_cand,
            dphi=dphi, edge_mean=edge_mean, edge_var=edge_var,
            edge_entropy=edge_ent, traffic=traffic, rng=rng, extras=extras,
        )
        pos, diag = select(state)
        bench.assert_no_evaluation_access(
            f"acquisition ({cfg.method}, budget={cfg.budget}, seed={cfg.seed}, round={rnd})"
        )
        chosen = int(candidates[pos])
        t_acq = time.time() - t0
        t_acq_total += t_acq

        # ---- reveal and update ---------------------------------------------
        new = bench.reveal(np.array([chosen]), noise_mode="deposited")
        observed_idx.append(chosen)
        observed_seq.append(str(new.sequences[0]))
        observed_val.append(float(new.values[0]))
        observed_var.append(float(new.variances[0]))

        t0 = time.time()
        model.refit(np.array(observed_seq), np.array(observed_val), np.array(observed_var))
        t_fit = time.time() - t0
        t_fit_total += t_fit

        picks.append({
            "round": rnd, "node": chosen,
            "sequence": str(new.sequences[0]),
            "acq_seconds": t_acq, "fit_seconds": t_fit, **diag,
        })

    js = np.array([h["jensen_shannon_nats"] for h in history])
    return {
        "method": cfg.method, "budget": cfg.budget, "seed": cfg.seed,
        "model": cfg.model_name, "n_rounds": cfg.n_rounds,
        "candidate_noise": cfg.candidate_noise,
        "posterior_mode": cfg.posterior_mode,
        "inflation": model.inflation,
        "history": history, "picks": picks,
        "js_initial": float(js[0]), "js_final": float(js[-1]),
        "js_delta": float(js[-1] - js[0]),
        # Area under the learning curve, normalised by the number of rounds, so
        # a method that improves early scores better than one that improves only
        # at the end. Lower is better.
        "auc_js": float(np.trapezoid(js) / (js.size - 1)) if js.size > 1 else float(js[0]),
        "timing": {
            "initial_fit_seconds": t_initial_fit,
            "acquisition_seconds_total": t_acq_total,
            "refit_seconds_total": t_fit_total,
            "eval_seconds_total": t_eval_total,
            "wall_seconds": time.time() - t_start,
        },
    }


def reference_distribution(bench, rule: TransitionModel, start: int) -> dict:
    """Reference endpoint distribution under the frozen rule, from the truth."""
    truth = bench.evaluation_view("reference under the frozen rule")
    bg = build_beneficial_graph(bench.graph, truth["fitness"], rule)
    return endpoint_distribution(bg, start, order=fitness_order(bg))
