"""Variance-component Gaussian process over the Hamming graph."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

MIN_OBS_VAR = 1e-8


def orthonormal_basis(k: int) -> np.ndarray:
    """(k, k) orthonormal basis of R^k whose first column is constant."""
    a = np.zeros((k, k))
    a[:, 0] = 1.0 / np.sqrt(k)
    a[:, 1:] = np.random.default_rng(0).standard_normal((k, k - 1))
    q, _ = np.linalg.qr(a)
    # Fix the sign so the first column stays the positive constant vector.
    if q[0, 0] < 0:
        q[:, 0] *= -1.0
    return q


@dataclass
class HammingBasis:
    """Orthonormal Kronecker basis over a fixed per-position residue alphabet."""

    residues: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        sizes = {len(r) for r in self.residues}
        if len(sizes) != 1:
            raise ValueError("all positions must share the same alphabet size")
        self.k = self.residues[0].__len__()
        self.L = len(self.residues)
        self._b = orthonormal_basis(self.k)
        self._index = [{res: i for i, res in enumerate(r)} for r in self.residues]
        self._orders = self._compute_orders()

    @property
    def dimension(self) -> int:
        return self.k**self.L

    @property
    def max_order(self) -> int:
        return self.L

    def _compute_orders(self) -> np.ndarray:
        """Interaction order of each Kronecker basis function."""
        orders = np.zeros(self.dimension, dtype=np.int64)
        for d in range(self.dimension):
            rem, o = d, 0
            for _ in range(self.L):
                if rem % self.k != 0:
                    o += 1
                rem //= self.k
            orders[d] = o
        return orders

    @property
    def orders(self) -> np.ndarray:
        return self._orders

    def multiplicities(self) -> dict[int, int]:
        v, c = np.unique(self._orders, return_counts=True)
        return {int(a): int(b) for a, b in zip(v, c)}

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        """(N, k^L) orthonormal design matrix, built by Kronecker products."""
        seqs = np.asarray(sequences).astype(str)
        n = seqs.shape[0]
        out = np.ones((n, 1), dtype=np.float64)
        for p in range(self.L):
            lookup = self._index[p]
            dig = np.fromiter((lookup[s[p]] for s in seqs), dtype=np.int64, count=n)
            rows = self._b[dig]  # (n, k)
            out = (out[:, :, None] * rows[:, None, :]).reshape(n, -1)
        return out


@dataclass
class VarianceComponentGP:
    """GP with order-stratified prior variance; equivalently a Hamming-kernel GP."""

    basis: HammingBasis
    log_lambda: np.ndarray | None = None
    noise_var_extra: float = 0.0

    _obs_seq: np.ndarray | None = field(default=None, init=False, repr=False)
    _phi_obs: np.ndarray | None = field(default=None, init=False, repr=False)
    _chol: tuple | None = field(default=None, init=False, repr=False)
    _alpha: np.ndarray | None = field(default=None, init=False, repr=False)
    _obs_var: np.ndarray | None = field(default=None, init=False, repr=False)
    _y: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.log_lambda is None:
            # Decaying default: higher-order components shrunk harder.
            self.log_lambda = np.log(
                np.array([25.0, 4.0, 1.0] + [0.25, 0.0625][: self.basis.L - 2])
            )
        self.log_lambda = np.asarray(self.log_lambda, dtype=np.float64)
        if self.log_lambda.size != self.basis.L + 1:
            raise ValueError(
                f"log_lambda must have {self.basis.L + 1} entries, one per order"
            )

    # ------------------------------------------------------------------ prior
    def component_variances(self) -> np.ndarray:
        """(k^L,) prior variance of each basis coefficient."""
        return np.exp(self.log_lambda)[self.basis.orders]

    def kernel(self, phi_a: np.ndarray, phi_b: np.ndarray) -> np.ndarray:
        """K = Phi_a diag(lambda) Phi_b^T."""
        lam = self.component_variances()
        return (phi_a * lam[None, :]) @ phi_b.T

    # -------------------------------------------------------------------- fit
    def fit(
        self, sequences: np.ndarray, y: np.ndarray, y_var: np.ndarray | None = None
    ) -> "VarianceComponentGP":
        phi = self.basis.transform(sequences)
        y = np.asarray(y, dtype=np.float64)
        n = y.shape[0]
        r = self._obs_variance(y_var, n)

        kxx = self.kernel(phi, phi)
        kxx[np.diag_indices_from(kxx)] += r
        self._chol = cho_factor(kxx, lower=True, check_finite=False)
        self._alpha = cho_solve(self._chol, y, check_finite=False)
        self._obs_seq = np.asarray(sequences).astype(str)
        self._phi_obs = phi
        self._obs_var = r
        self._y = y
        return self

    def _obs_variance(self, y_var, n) -> np.ndarray:
        base = np.zeros(n) if y_var is None else np.asarray(y_var, dtype=np.float64)
        return np.maximum(base + self.noise_var_extra, MIN_OBS_VAR)

    def _require_fit(self) -> None:
        if self._chol is None:
            raise RuntimeError("model is not fitted")

    # ------------------------------------------------------------- prediction
    def predict_mean(self, sequences: np.ndarray) -> np.ndarray:
        self._require_fit()
        phi = self.basis.transform(sequences)
        return self.kernel(phi, self._phi_obs) @ self._alpha

    def predict_variance(
        self, sequences: np.ndarray, *, include_observation_noise: bool = False,
        y_var: np.ndarray | None = None,
    ) -> np.ndarray:
        self._require_fit()
        phi = self.basis.transform(sequences)
        lam = self.component_variances()
        prior_var = (phi**2 * lam[None, :]).sum(axis=1)
        kxs = self.kernel(phi, self._phi_obs)        # (N, n)
        l, lower = self._chol
        w = solve_triangular(l, kxs.T, lower=lower, check_finite=False)
        v = prior_var - np.einsum("ij,ij->j", w, w)
        v = np.maximum(v, 0.0)
        if include_observation_noise:
            extra = self.noise_var_extra
            if y_var is not None:
                extra = extra + np.asarray(y_var, dtype=np.float64)
            v = v + extra
        return v

    def predict_difference(self, u_seq, v_seq) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance of f(v) - f(u), with the covariance."""
        self._require_fit()
        phi_u = self.basis.transform(np.atleast_1d(u_seq))
        phi_v = self.basis.transform(np.atleast_1d(v_seq))
        dphi = phi_v - phi_u
        lam = self.component_variances()
        prior_var = (dphi**2 * lam[None, :]).sum(axis=1)
        kds = (dphi * lam[None, :]) @ self._phi_obs.T
        l, lower = self._chol
        w = solve_triangular(l, kds.T, lower=lower, check_finite=False)
        var = np.maximum(prior_var - np.einsum("ij,ij->j", w, w), 0.0)
        return kds @ self._alpha, var

    def probability_beneficial(self, u_seq, v_seq, *, delta: float = 0.0) -> np.ndarray:
        from scipy.stats import norm

        mean, var = self.predict_difference(u_seq, v_seq)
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

    # --------------------------------------------------- pathwise conditioning
    def sample_joint(
        self, sequences: np.ndarray, n_samples: int, *, seed: int = 0,
        batch_size: int = 128,
    ) -> np.ndarray:
        """(n_samples, N) coherent landscapes via Matheron's rule."""
        self._require_fit()
        phi = self.basis.transform(sequences)
        lam = self.component_variances()
        sd = np.sqrt(lam)
        rng = np.random.default_rng(seed)
        n_obs = self._phi_obs.shape[0]

        kxs = self.kernel(phi, self._phi_obs)          # (N, n)
        out = np.empty((n_samples, phi.shape[0]), dtype=np.float64)
        done = 0
        while done < n_samples:
            m = min(batch_size, n_samples - done)
            w = rng.standard_normal((self.basis.dimension, m)) * sd[:, None]
            f_prior_star = phi @ w                      # (N, m)
            f_prior_obs = self._phi_obs @ w             # (n, m)
            eps = rng.standard_normal((n_obs, m)) * np.sqrt(self._obs_var)[:, None]
            resid = self._y[:, None] - f_prior_obs - eps
            corr = kxs @ cho_solve(self._chol, resid, check_finite=False)
            out[done : done + m] = (f_prior_star + corr).T
            done += m
        return out

    # --------------------------------------------------- marginal likelihood
    def order_grams(self, phi: np.ndarray) -> list[np.ndarray]:
        """Per-order Gram matrices G_j = Phi_j Phi_j^T."""
        return [
            phi[:, self.basis.orders == j] @ phi[:, self.basis.orders == j].T
            for j in range(self.basis.L + 1)
        ]

    @staticmethod
    def _evidence_from_grams(
        grams: list[np.ndarray], y: np.ndarray, r: np.ndarray,
        log_lambda: np.ndarray,
    ) -> float:
        n = y.shape[0]
        lam = np.exp(np.asarray(log_lambda))
        k = np.zeros_like(grams[0])
        for j, g in enumerate(grams):
            if lam[j] > 0:
                k += lam[j] * g
        k[np.diag_indices_from(k)] += r
        try:
            l = np.linalg.cholesky(k)
        except np.linalg.LinAlgError:
            return -np.inf
        sol = solve_triangular(l, y, lower=True, check_finite=False)
        logdet = 2.0 * np.sum(np.log(np.diag(l)))
        return float(-0.5 * (n * np.log(2 * np.pi) + logdet + sol @ sol))

    def log_evidence(
        self, sequences: np.ndarray, y: np.ndarray, y_var: np.ndarray | None,
        log_lambda: np.ndarray, noise_var_extra: float,
    ) -> float:
        phi = self.basis.transform(sequences)
        y = np.asarray(y, dtype=np.float64)
        n = y.shape[0]
        r = np.maximum(
            (np.zeros(n) if y_var is None else np.asarray(y_var)) + noise_var_extra,
            MIN_OBS_VAR,
        )
        return self._evidence_from_grams(
            self.order_grams(phi), y, r, np.asarray(log_lambda)
        )

    def fit_hyperparameters(
        self, sequences: np.ndarray, y: np.ndarray, y_var: np.ndarray | None = None,
        *, init_log_lambda: np.ndarray | None = None,
        init_extra: float = 0.09, maxiter: int = 200,
        max_fit_obs: int = 512, seed: int = 0,
    ) -> tuple[np.ndarray, float]:
        """Fit order variances and extra noise by observed-data evidence."""
        n_order = self.basis.L + 1
        sequences = np.asarray(sequences)
        y = np.asarray(y, dtype=np.float64)
        if y.shape[0] > max_fit_obs:
            sub = np.random.default_rng(seed).choice(
                y.shape[0], size=max_fit_obs, replace=False
            )
            sequences, y = sequences[sub], y[sub]
            y_var = None if y_var is None else np.asarray(y_var)[sub]
        if init_log_lambda is not None:
            z0 = np.asarray(init_log_lambda, dtype=np.float64)
        else:
            # Data-driven start: split the observed variance across orders with
            # geometric decay, divided by each order's multiplicity so that the
            # implied prior variance of f(x) is of the right magnitude rather
            # than L orders of magnitude too large. Starting from the generic
            # default made the optimiser wander onto the clip boundary.
            mult = self.basis.multiplicities()
            total = float(np.var(np.asarray(y, dtype=np.float64))) or 1.0
            decay = 0.35 ** np.arange(n_order)
            share = decay / decay.sum()
            z0 = np.log(
                np.maximum(
                    total * share / np.array([mult.get(j, 1) for j in range(n_order)]),
                    1e-8,
                )
            )
        log_lambda0 = float(np.log(1e4))   # flat prior on the landscape mean
        z0 = np.concatenate([z0[1:], [np.log(max(init_extra, 1e-6))]])

        def expand(z: np.ndarray) -> tuple[np.ndarray, float]:
            ll = np.concatenate(
                [[log_lambda0], np.clip(z[: n_order - 1], -14.0, 10.0)]
            )
            extra = float(np.exp(np.clip(z[n_order - 1], -14.0, 4.0)))
            return ll, extra

        phi_fit = self.basis.transform(sequences)
        grams = self.order_grams(phi_fit)
        base_var = (
            np.zeros(y.shape[0]) if y_var is None else np.asarray(y_var, dtype=np.float64)
        )

        def neg(z: np.ndarray) -> float:
            ll, extra = expand(z)
            r = np.maximum(base_var + extra, MIN_OBS_VAR)
            v = self._evidence_from_grams(grams, y, r, ll)
            return -v if np.isfinite(v) else 1e12

        # Each evidence evaluation is an n x n Cholesky, so the iteration cap
        # scales down with the observation budget to keep fit time roughly flat.
        best = None
        for jitter in (0.0, 1.0, -1.0):
            start = z0 + jitter * np.concatenate(
                [np.linspace(0.0, -1.0, n_order - 1), [0.0]]
            )
            res = minimize(neg, start, method="Nelder-Mead",
                           options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-3})
            res = minimize(neg, res.x, method="Nelder-Mead",
                           options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-4})
            if best is None or res.fun < best.fun:
                best = res
        return expand(best.x)
