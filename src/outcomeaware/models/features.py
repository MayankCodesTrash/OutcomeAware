"""Non-redundant genotype feature encoding."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


def encoding_dimension(n_positions: int, n_residues: int, order: int = 2) -> int:
    """Number of columns in the reference-coded design.

    For L = 4, k = 8: order 1 -> 29, order 2 -> 323, order 3 -> 1695.
    """
    k = n_residues - 1
    d = 1 + n_positions * k
    if order >= 2:
        d += len(list(combinations(range(n_positions), 2))) * k * k
    if order >= 3:
        d += len(list(combinations(range(n_positions), 3))) * k**3
    return d


@dataclass
class FeatureEncoder:
    """Reference-coded features for a fixed per-position residue alphabet."""

    residues: tuple[tuple[str, ...], ...]
    order: int = 2

    def __post_init__(self) -> None:
        if self.order not in (1, 2, 3):
            raise ValueError("order must be 1, 2 or 3")
        sizes = {len(r) for r in self.residues}
        if len(sizes) != 1:
            raise ValueError(
                "this encoder assumes the same number of residues at every "
                f"position; saw sizes {sorted(sizes)}"
            )
        if any(len(set(r)) != len(r) for r in self.residues):
            raise ValueError("duplicate residues within a position")
        self._k = self.residues[0].__len__()
        self._L = len(self.residues)
        self._index = [
            {res: i for i, res in enumerate(r)} for r in self.residues
        ]
        self._pairs = list(combinations(range(self._L), 2))
        self._triples = list(combinations(range(self._L), 3))

    @property
    def n_positions(self) -> int:
        return self._L

    @property
    def n_residues(self) -> int:
        return self._k

    @property
    def dimension(self) -> int:
        return encoding_dimension(self._L, self._k, self.order)

    @property
    def reference_genotype(self) -> str:
        return "".join(r[0] for r in self.residues)

    def block_slices(self) -> dict[str, slice]:
        """Column ranges of the intercept, main-effect and pairwise blocks."""
        k = self._k - 1
        out = {"intercept": slice(0, 1), "main": slice(1, 1 + self._L * k)}
        start = 1 + self._L * k
        if self.order >= 2:
            n_pair = len(self._pairs) * k * k
            out["pairwise"] = slice(start, start + n_pair)
            start += n_pair
        if self.order >= 3:
            out["third"] = slice(start, start + len(self._triples) * k**3)
        return out

    def feature_names(self) -> list[str]:
        names = ["intercept"]
        for p in range(self._L):
            for res in self.residues[p][1:]:
                names.append(f"p{p}={res}")
        if self.order >= 2:
            for p, q in self._pairs:
                for a in self.residues[p][1:]:
                    for b in self.residues[q][1:]:
                        names.append(f"p{p}={a}&p{q}={b}")
        if self.order >= 3:
            for p, q, r in self._triples:
                for a in self.residues[p][1:]:
                    for b in self.residues[q][1:]:
                        for c in self.residues[r][1:]:
                            names.append(f"p{p}={a}&p{q}={b}&p{r}={c}")
        return names

    def digits(self, sequences: np.ndarray) -> np.ndarray:
        """(N, L) residue indices; raises on a residue outside the alphabet."""
        seqs = np.asarray(sequences).astype(str)
        out = np.empty((seqs.shape[0], self._L), dtype=np.int64)
        for p in range(self._L):
            lookup = self._index[p]
            try:
                out[:, p] = [lookup[s[p]] for s in seqs]
            except KeyError as exc:
                raise ValueError(
                    f"residue {exc.args[0]!r} at position {p} is outside this "
                    f"encoder's alphabet {self.residues[p]}"
                ) from None
        return out

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        """(N, d) reference-coded design matrix."""
        dig = self.digits(sequences)
        n = dig.shape[0]
        k = self._k - 1
        phi = np.zeros((n, self.dimension), dtype=np.float64)
        phi[:, 0] = 1.0

        # Main effects: column (1 + p*k + (digit - 1)) when digit != reference.
        for p in range(self._L):
            d = dig[:, p]
            nz = d > 0
            phi[nz, 1 + p * k + (d[nz] - 1)] = 1.0

        if self.order >= 2:
            base = 1 + self._L * k
            for j, (p, q) in enumerate(self._pairs):
                dp, dq = dig[:, p], dig[:, q]
                nz = (dp > 0) & (dq > 0)
                col = base + j * k * k + (dp[nz] - 1) * k + (dq[nz] - 1)
                phi[nz, col] = 1.0

        if self.order >= 3:
            base3 = self.block_slices()["third"].start
            for j, (p, q, r) in enumerate(self._triples):
                dp, dq, dr = dig[:, p], dig[:, q], dig[:, r]
                nz = (dp > 0) & (dq > 0) & (dr > 0)
                col = (
                    base3 + j * k**3
                    + (dp[nz] - 1) * k * k + (dq[nz] - 1) * k + (dr[nz] - 1)
                )
                phi[nz, col] = 1.0
        return phi
