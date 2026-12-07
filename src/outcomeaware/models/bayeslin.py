"""Bayesian linear model of genotype fitness with a coherent joint posterior."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from outcomeaware.models.features import FeatureEncoder

#: Floor on observation variance, so a genotype reported with zero variance
#: cannot produce an infinite precision weight.
MIN_OBS_VAR = 1e-8


@dataclass
class PriorSpec:
    """Block prior scales (standard deviations) and optional extra noise."""

    intercept_sd: float = 5.0
    main_sd: float = 2.0
    pairwise_sd: float = 1.0
    third_sd: float = 0.3
    extra_noise_sd: float = 0.0
    mu0_intercept: float = 0.0

    def as_dict(self) -> dict:
        return {
            "intercept_sd": float(self.intercept_sd),
            "main_sd": float(self.main_sd),
            "pairwise_sd": float(self.pairwise_sd),
            "third_sd": float(self.third_sd),
            "extra_noise_sd": float(self.extra_noise_sd),
            "mu0_intercept": float(self.mu0_intercept),
        }


@dataclass
class BayesianLinearFitness:
    """Bayesian linear fitness model over a fixed genotype alphabet."""

    encoder: FeatureEncoder
    prior: PriorSpec = field(default_factory=PriorSpec)

    _chol: tuple | None = field(default=None, init=False, repr=False)
    _mu: np.ndarray | None = field(default=None, init=False, repr=False)
    _n_obs: int = field(default=0, init=False)
    _fit_log: dict = field(default_factory=dict, init=False, repr=False)

    # ------------------------------------------------------------------ prior
    def _prior_sd_vector(self, prior: PriorSpec | None = None) -> np.ndarray:
        p = prior or self.prior
        sd = np.empty(self.encoder.dimension, dtype=np.float64)
        blocks = self.encoder.block_slices()
        sd[blocks["intercept"]] = p.intercept_sd
        sd[blocks["main"]] = p.main_sd
        if "pairwise" in blocks:
            sd[blocks["pairwise"]] = p.pairwise_sd
        if "third" in blocks:
            sd[blocks["third"]] = p.third_sd
        return sd

    def _prior_mean_vector(self, prior: PriorSpec | None = None) -> np.ndarray:
        p = prior or self.prior
        mu0 = np.zeros(self.encoder.dimension, dtype=np.float64)
        mu0[self.encoder.block_slices()["intercept"]] = p.mu0_intercept
        return mu0

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        sequences: np.ndarray,
        y: np.ndarray,
        y_var: np.ndarray | None = None,
        *,
        prior: PriorSpec | None = None,
    ) -> "BayesianLinearFitness":
        """Condition on observations."""
        prior = prior or self.prior
        phi = self.encoder.transform(sequences)
        y = np.asarray(y, dtype=np.float64)
        if phi.shape[0] != y.shape[0]:
            raise ValueError("sequences and y must have the same length")
        r = self._obs_variance(y_var, y.shape[0], prior)

        sd0 = self._prior_sd_vector(prior)
        mu0 = self._prior_mean_vector(prior)
        prec0 = 1.0 / sd0**2

        a = (phi.T * (1.0 / r)) @ phi
        a[np.diag_indices_from(a)] += prec0
        b = phi.T @ (y / r) + prec0 * mu0

        chol = cho_factor(a, lower=True, check_finite=False)
        self._chol = chol
        self._mu = cho_solve(chol, b, check_finite=False)
        self._n_obs = int(y.shape[0])
        self._fit_log = {
            "n_obs": self._n_obs,
            "prior": prior.as_dict(),
            "order": self.encoder.order,
            "dimension": self.encoder.dimension,
        }
        self.prior = prior
        return self

    def _obs_variance(
        self, y_var: np.ndarray | None, n: int, prior: PriorSpec
    ) -> np.ndarray:
        if y_var is None:
            base = np.zeros(n, dtype=np.float64)
        else:
            base = np.asarray(y_var, dtype=np.float64).copy()
            if base.shape[0] != n:
                raise ValueError("y_var length does not match observations")
            if np.any(base < 0):
                raise ValueError("negative observation variance")
        r = base + prior.extra_noise_sd**2
        return np.maximum(r, MIN_OBS_VAR)

    def _require_fit(self) -> None:
        if self._chol is None or self._mu is None:
            raise RuntimeError("model is not fitted")

    # ------------------------------------------------------------- prediction
    def predict_mean(self, sequences: np.ndarray) -> np.ndarray:
        self._require_fit()
        return self.encoder.transform(sequences) @ self._mu

    def predict_variance(
        self, sequences: np.ndarray, *, include_observation_noise: bool = False,
        y_var: np.ndarray | None = None,
    ) -> np.ndarray:
        """Marginal variance of the latent fitness at each genotype."""
        self._require_fit()
        phi = self.encoder.transform(sequences)
        v = self._quadratic_form_diag(phi)
        if include_observation_noise:
            extra = self.prior.extra_noise_sd**2
            if y_var is not None:
                extra = extra + np.asarray(y_var, dtype=np.float64)
            v = v + extra
        return v

    def _quadratic_form_diag(self, phi: np.ndarray) -> np.ndarray:
        """diag(Phi Sigma Phi^T) without forming Sigma or the N x N product."""
        l, lower = self._chol
        # Sigma = A^-1 = L^-T L^-1 (lower) so phi Sigma phi^T row-wise is
        # ||L^-1 phi_i||^2.
        w = solve_triangular(l, phi.T, lower=lower, check_finite=False)
        return np.einsum("ij,ij->j", w, w)

    def posterior_covariance(self, sequences: np.ndarray) -> np.ndarray:
        """Dense genotype covariance. Only for small sets (tests, diagnostics)."""
        self._require_fit()
        phi = self.encoder.transform(sequences)
        if phi.shape[0] > 2000:
            raise ValueError(
                f"refusing to build a dense {phi.shape[0]}x{phi.shape[0]} "
                "covariance; use sample_joint or predict_difference instead"
            )
        l, lower = self._chol
        w = solve_triangular(l, phi.T, lower=lower, check_finite=False)
        return w.T @ w

    @property
    def parameter_mean(self) -> np.ndarray:
        self._require_fit()
        return self._mu.copy()

    def parameter_covariance(self) -> np.ndarray:
        self._require_fit()
        d = self.encoder.dimension
        return cho_solve(self._chol, np.eye(d), check_finite=False)

    # ----------------------------------------------------------- joint sampling
    def sample_parameters(self, n_samples: int, *, seed: int = 0) -> np.ndarray:
        """(n_samples, d) draws from N(mu_t, Sigma_t)."""
        self._require_fit()
        rng = np.random.default_rng(seed)
        l, lower = self._chol
        z = rng.standard_normal((self.encoder.dimension, n_samples))
        delta = solve_triangular(l, z, lower=lower, trans="T", check_finite=False)
        return (self._mu[:, None] + delta).T

    def sample_joint(
        self,
        sequences: np.ndarray,
        n_samples: int,
        *,
        seed: int = 0,
        batch_size: int = 256,
    ) -> np.ndarray:
        """(n_samples, N) coherent sampled fitness landscapes."""
        self._require_fit()
        phi = self.encoder.transform(sequences)
        out = np.empty((n_samples, phi.shape[0]), dtype=np.float64)
        rng = np.random.default_rng(seed)
        l, lower = self._chol
        done = 0
        while done < n_samples:
            m = min(batch_size, n_samples - done)
            z = rng.standard_normal((self.encoder.dimension, m))
            delta = solve_triangular(
                l, z, lower=lower, trans="T", check_finite=False
            )
            theta = self._mu[:, None] + delta
            out[done : done + m] = (phi @ theta).T
            done += m
        return out

    # ------------------------------------------------------------- differences
    def predict_difference(
        self, u_sequences: np.ndarray, v_sequences: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance of f(v) - f(u), using the covariance."""
        self._require_fit()
        phi_u = self.encoder.transform(np.atleast_1d(u_sequences))
        phi_v = self.encoder.transform(np.atleast_1d(v_sequences))
        if phi_u.shape != phi_v.shape:
            raise ValueError("u and v must have the same length")
        dphi = phi_v - phi_u
        mean = dphi @ self._mu
        var = self._quadratic_form_diag(dphi)
        return mean, np.maximum(var, 0.0)

    def probability_beneficial(
        self,
        u_sequences: np.ndarray,
        v_sequences: np.ndarray,
        *,
        delta: float = 0.0,
    ) -> np.ndarray:
        """P(f(v) - f(u) > delta | D)."""
        from scipy.stats import norm

        mean, var = self.predict_difference(u_sequences, v_sequences)
        sd = np.sqrt(var)
        out = np.empty_like(mean)
        degenerate = sd <= 0
        if np.any(degenerate):
            m = mean[degenerate]
            out[degenerate] = np.where(m > delta, 1.0, np.where(m < delta, 0.0, 0.5))
        live = ~degenerate
        if np.any(live):
            out[live] = norm.cdf((mean[live] - delta) / sd[live])
        return out

    # --------------------------------------------------- marginal likelihood
    def log_evidence(
        self,
        sequences: np.ndarray,
        y: np.ndarray,
        y_var: np.ndarray | None,
        prior: PriorSpec,
    ) -> float:
        """Log marginal likelihood of the observed data under `prior`."""
        phi = self.encoder.transform(sequences)
        y = np.asarray(y, dtype=np.float64)
        n = y.shape[0]
        r = self._obs_variance(y_var, n, prior)
        sd0 = self._prior_sd_vector(prior)
        mu0 = self._prior_mean_vector(prior)
        prec0 = 1.0 / sd0**2

        d = phi.shape[1]
        if n < d:
            # Dual (function-space) form: exact, and an n x n solve instead of
            # d x d when there are fewer observations than parameters.
            c = (phi * (sd0**2)[None, :]) @ phi.T
            c[np.diag_indices_from(c)] += r
            try:
                lc = cholesky(c, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return -np.inf
            resid = y - phi @ mu0
            sol = solve_triangular(lc, resid, lower=True, check_finite=False)
            logdet_c = 2.0 * np.sum(np.log(np.diag(lc)))
            return -0.5 * (n * np.log(2 * np.pi) + logdet_c + float(sol @ sol))

        a = (phi.T * (1.0 / r)) @ phi
        a[np.diag_indices_from(a)] += prec0
        b = phi.T @ (y / r) + prec0 * mu0
        try:
            la = cholesky(a, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf
        logdet_a = 2.0 * np.sum(np.log(np.diag(la)))
        logdet_r = float(np.sum(np.log(r)))
        logdet_s0 = float(np.sum(np.log(sd0**2)))
        sol = solve_triangular(la, b, lower=True, check_finite=False)
        quad = float(y @ (y / r)) - float(sol @ sol)
        # Prior-mean contribution: the mu0 term enters through b and through
        # mu0^T Sigma0^-1 mu0.
        quad += float(mu0 @ (prec0 * mu0))
        return -0.5 * (n * np.log(2 * np.pi) + logdet_r + logdet_s0 + logdet_a + quad)

    def fit_hyperparameters(
        self,
        sequences: np.ndarray,
        y: np.ndarray,
        y_var: np.ndarray | None = None,
        *,
        init: PriorSpec | None = None,
        optimise_extra_noise: bool = True,
        bounds_log10: tuple[float, float] = (-2.0, 1.5),
    ) -> PriorSpec:
        """Select prior scales by maximising the observed-data log evidence."""
        init = init or self.prior
        lo, hi = bounds_log10
        # With order == 1 there is no pairwise block, so its scale is not
        # identifiable; optimising it would let the search wander over an
        # irrelevant direction and report a meaningless value.
        blocks = self.encoder.block_slices()
        has_pairwise = "pairwise" in blocks
        has_third = "third" in blocks

        def unpack(z: np.ndarray) -> PriorSpec:
            main = 10.0 ** float(np.clip(z[0], lo, hi))
            pair = (
                10.0 ** float(np.clip(z[1], lo, hi))
                if has_pairwise
                else init.pairwise_sd
            )
            extra = (
                10.0 ** float(np.clip(z[2], lo, hi)) if optimise_extra_noise else init.extra_noise_sd
            )
            third = (
                10.0 ** float(np.clip(z[3], lo, hi))
                if (has_third and z.size > 3)
                else init.third_sd
            )
            return PriorSpec(
                intercept_sd=init.intercept_sd,
                main_sd=main,
                pairwise_sd=pair,
                third_sd=third,
                extra_noise_sd=extra,
                mu0_intercept=init.mu0_intercept,
            )

        def neg(z: np.ndarray) -> float:
            val = self.log_evidence(sequences, y, y_var, unpack(z))
            return -val if np.isfinite(val) else 1e12

        z0 = [np.log10(max(init.main_sd, 1e-2))]
        if has_pairwise:
            z0.append(np.log10(max(init.pairwise_sd, 1e-2)))
        else:
            z0.append(0.0)  # placeholder, ignored by unpack
        if optimise_extra_noise:
            z0.append(np.log10(max(init.extra_noise_sd, 1e-2)))
        else:
            z0.append(0.0)
        if has_third:
            z0.append(np.log10(max(init.third_sd, 1e-2)))
        # Each evidence evaluation costs a d x d Cholesky, so the number of
        # restarts is scaled down for high-dimensional encodings. The surface is
        # smooth in these two-to-four scale parameters, so a single good start
        # is adequate there.
        jitters = [[0.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.0, -0.3], [-0.5, 0.5, 0.3, 0.2]]
        best = None
        for jitter in jitters:
            start = np.array(z0) + np.array(jitter[: len(z0)])
            res = minimize(
                neg, start, method="Nelder-Mead",
                options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3},
            )
            if best is None or res.fun < best.fun:
                best = res
        return unpack(best.x)
