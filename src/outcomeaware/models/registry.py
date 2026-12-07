"""Unified interface over the candidate fitness models, for fair comparison."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from outcomeaware.models.bayeslin import BayesianLinearFitness, PriorSpec
from outcomeaware.models.features import FeatureEncoder
from outcomeaware.models.vcgp import HammingBasis, VarianceComponentGP


@dataclass
class LinearModelAdapter:
    """Bayesian linear model at a chosen interaction order."""

    residues: tuple[tuple[str, ...], ...]
    order: int
    cfg: dict
    name: str = "pairwise"
    model: BayesianLinearFitness | None = field(default=None, init=False)
    prior: PriorSpec | None = field(default=None, init=False)
    fit_info: dict = field(default_factory=dict, init=False)

    def _init_prior(self) -> PriorSpec:
        return PriorSpec(
            intercept_sd=self.cfg["intercept_sd"],
            main_sd=self.cfg["init_main_sd"],
            pairwise_sd=self.cfg["init_pairwise_sd"],
            third_sd=self.cfg.get("init_third_sd", 0.3),
            extra_noise_sd=self.cfg["init_extra_noise_sd"],
        )

    def fit(self, sequences, y, y_var=None) -> "LinearModelAdapter":
        enc = FeatureEncoder(self.residues, order=self.order)
        m = BayesianLinearFitness(encoder=enc, prior=self._init_prior())
        prior = m.fit_hyperparameters(
            sequences, y, y_var, init=self._init_prior(),
            optimise_extra_noise=self.cfg.get("optimise_extra_noise", True),
        )
        m.fit(sequences, y, y_var, prior=prior)
        self.model, self.prior = m, prior
        self.fit_info = {"prior": prior.as_dict(), "dimension": enc.dimension}
        return self

    def predict_mean(self, s):
        return self.model.predict_mean(s)

    def predict_variance(self, s, *, include_observation_noise=False, y_var=None):
        return self.model.predict_variance(
            s, include_observation_noise=include_observation_noise, y_var=y_var
        )

    def predict_difference(self, u, v):
        return self.model.predict_difference(u, v)

    def probability_beneficial(self, u, v, *, delta=0.0):
        return self.model.probability_beneficial(u, v, delta=delta)

    def sample_joint(self, s, n, *, seed=0):
        return self.model.sample_joint(s, n, seed=seed)


@dataclass
class VCGPAdapter:
    """Variance-component GP over the orthonormal Hamming basis."""

    residues: tuple[tuple[str, ...], ...]
    cfg: dict
    name: str = "vc_gp"
    model: VarianceComponentGP | None = field(default=None, init=False)
    fit_info: dict = field(default_factory=dict, init=False)
    _basis: HammingBasis | None = field(default=None, init=False, repr=False)

    def fit(self, sequences, y, y_var=None) -> "VCGPAdapter":
        if self._basis is None:
            self._basis = HammingBasis(self.residues)
        gp = VarianceComponentGP(basis=self._basis)
        ll, extra = gp.fit_hyperparameters(
            sequences, y, y_var,
            init_extra=self.cfg.get("init_extra_noise_sd", 0.3) ** 2,
            max_fit_obs=self.cfg.get("vcgp_max_fit_obs", 1024),
        )
        gp.log_lambda, gp.noise_var_extra = ll, extra
        gp.fit(sequences, y, y_var)
        self.model = gp
        self.fit_info = {
            "order_variances": np.exp(ll).tolist(),
            "extra_noise_var": float(extra),
            "dimension": self._basis.dimension,
        }
        return self

    def predict_mean(self, s):
        return self.model.predict_mean(s)

    def predict_variance(self, s, *, include_observation_noise=False, y_var=None):
        return self.model.predict_variance(
            s, include_observation_noise=include_observation_noise, y_var=y_var
        )

    def predict_difference(self, u, v):
        return self.model.predict_difference(u, v)

    def probability_beneficial(self, u, v, *, delta=0.0):
        return self.model.probability_beneficial(u, v, delta=delta)

    def sample_joint(self, s, n, *, seed=0):
        return self.model.sample_joint(s, n, seed=seed)


@dataclass
class CalibratedPairwiseAdapter:
    """Pairwise model with a cross-validated latent-variance inflation."""

    residues: tuple[tuple[str, ...], ...]
    cfg: dict
    n_folds: int = 5
    max_inflation: float = 25.0
    name: str = "calibrated_pairwise"
    base: LinearModelAdapter | None = field(default=None, init=False)
    inflation: float = field(default=1.0, init=False)
    fit_info: dict = field(default_factory=dict, init=False)

    def fit(self, sequences, y, y_var=None) -> "CalibratedPairwiseAdapter":
        sequences = np.asarray(sequences)
        y = np.asarray(y, dtype=np.float64)
        yv = np.zeros_like(y) if y_var is None else np.asarray(y_var, dtype=np.float64)
        n = y.shape[0]

        rng = np.random.default_rng(0)
        folds = rng.permutation(n) % min(self.n_folds, n)
        sq_err, lat_var, obs_var = [], [], []
        for f in range(min(self.n_folds, n)):
            tr, te = folds != f, folds == f
            if tr.sum() < 5 or te.sum() == 0:
                continue
            m = LinearModelAdapter(self.residues, 2, self.cfg).fit(
                sequences[tr], y[tr], yv[tr]
            )
            mu = m.predict_mean(sequences[te])
            v = m.predict_variance(sequences[te])
            sq_err.append((y[te] - mu) ** 2)
            lat_var.append(v)
            obs_var.append(yv[te])

        if sq_err:
            se = np.concatenate(sq_err)
            lv = np.concatenate(lat_var)
            ov = np.concatenate(obs_var)
            num = float(np.mean(se - ov))
            den = float(np.mean(lv))
            s = num / den if den > 0 else 1.0
            self.inflation = float(np.clip(s, 1.0, self.max_inflation))
        else:
            self.inflation = 1.0

        self.base = LinearModelAdapter(self.residues, 2, self.cfg).fit(sequences, y, yv)
        self.fit_info = {
            "latent_variance_inflation": self.inflation,
            "n_folds_used": int(len(sq_err)),
            **self.base.fit_info,
        }
        return self

    def predict_mean(self, s):
        return self.base.predict_mean(s)

    def predict_variance(self, s, *, include_observation_noise=False, y_var=None):
        v = self.base.predict_variance(s) * self.inflation
        if include_observation_noise:
            extra = self.base.prior.extra_noise_sd**2
            if y_var is not None:
                extra = extra + np.asarray(y_var, dtype=np.float64)
            v = v + extra
        return v

    def predict_difference(self, u, v):
        mean, var = self.base.predict_difference(u, v)
        return mean, var * self.inflation

    def probability_beneficial(self, u, v, *, delta=0.0):
        from scipy.stats import norm

        mean, var = self.predict_difference(u, v)
        sd = np.sqrt(var)
        out = np.empty_like(mean)
        deg = sd <= 0
        if np.any(deg):
            m = mean[deg]
            out[deg] = np.where(m > delta, 1.0, np.where(m < delta, 0.0, 0.5))
        live = ~deg
        if np.any(live):
            out[live] = norm.cdf((mean[live] - delta) / sd[live])
        return out

    def sample_joint(self, s, n, *, seed=0):
        """Inflated draws: mean plus scaled deviations, preserving correlations."""
        draws = self.base.sample_joint(s, n, seed=seed)
        mu = self.base.predict_mean(s)
        return mu[None, :] + (draws - mu[None, :]) * np.sqrt(self.inflation)


def build_model(name: str, residues, cfg: dict):
    if name == "main_effects":
        return LinearModelAdapter(residues, 1, cfg, name=name)
    if name == "pairwise":
        return LinearModelAdapter(residues, 2, cfg, name=name)
    if name == "third_order":
        return LinearModelAdapter(residues, 3, cfg, name=name)
    if name == "vc_gp":
        return VCGPAdapter(residues, cfg, name=name)
    if name == "calibrated_pairwise":
        return CalibratedPairwiseAdapter(residues, cfg, name=name)
    raise ValueError(f"unknown model {name!r}")
