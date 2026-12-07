"""Observation protocol with explicit leakage separation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from outcomeaware.data.graph import MutationalGraph


@dataclass(frozen=True)
class Observations:
    """What the modeller is allowed to see."""

    indices: np.ndarray
    sequences: np.ndarray
    values: np.ndarray
    variances: np.ndarray
    noise_mode: str

    def __len__(self) -> int:
        return int(self.indices.shape[0])


@dataclass
class HiddenBenchmark:
    """A complete slice whose fitness values are hidden except where revealed."""

    name: str
    sequences: np.ndarray
    fitness: np.ndarray
    fitness_var: np.ndarray
    graph: MutationalGraph
    residues: tuple[tuple[str, ...], ...]
    reference_endpoints: dict[str, dict[int, float]]
    starts: dict[str, dict]
    primary_model_label: str
    _eval_accesses: list[str] = field(default_factory=list, repr=False)

    @property
    def n_nodes(self) -> int:
        return int(self.sequences.shape[0])

    # ------------------------------------------------------------- revealing
    def reveal(
        self,
        indices: np.ndarray,
        *,
        noise_mode: str = "deposited",
        seed: int = 0,
    ) -> Observations:
        """Reveal measurements at `indices`."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_nodes):
            raise IndexError("observation index outside the benchmark")
        if np.unique(idx).size != idx.size:
            raise ValueError("duplicate observation indices")

        var = self.fitness_var[idx].copy()
        if noise_mode == "deposited":
            vals = self.fitness[idx].copy()
        elif noise_mode == "resampled":
            rng = np.random.default_rng(seed)
            vals = self.fitness[idx] + rng.normal(size=idx.shape[0]) * np.sqrt(
                np.clip(var, 0.0, None)
            )
        else:
            raise ValueError(f"unknown noise_mode {noise_mode!r}")

        return Observations(
            indices=idx,
            sequences=self.sequences[idx].copy(),
            values=vals,
            variances=var,
            noise_mode=noise_mode,
        )

    def sample_indices(
        self,
        budget: int,
        *,
        seed: int,
        include: tuple[int, ...] = (),
    ) -> np.ndarray:
        """Uniformly random initial sample of size `budget`."""
        if budget > self.n_nodes:
            raise ValueError("budget exceeds benchmark size")
        forced = np.unique(np.asarray(include, dtype=np.int64))
        if forced.size > budget:
            raise ValueError("more forced inclusions than budget")
        rng = np.random.default_rng(seed)
        pool = np.setdiff1d(np.arange(self.n_nodes), forced, assume_unique=False)
        extra = rng.choice(pool, size=budget - forced.size, replace=False)
        return np.sort(np.concatenate([forced, extra]))

    # ------------------------------------------------------------ evaluation
    def evaluation_view(self, reason: str) -> dict:
        """Hidden truth, for evaluation only. Every access is recorded."""
        self._eval_accesses.append(reason)
        return {
            "fitness": self.fitness,
            "fitness_var": self.fitness_var,
            "sequences": self.sequences,
            "reference_endpoints": self.reference_endpoints,
        }

    def evaluation_access_log(self) -> list[str]:
        return list(self._eval_accesses)

    def reset_evaluation_log(self) -> None:
        self._eval_accesses.clear()

    def assert_no_evaluation_access(self, context: str = "") -> None:
        if self._eval_accesses:
            where = context or "a leakage-free section"
            raise AssertionError(
                f"hidden benchmark values were accessed during {where}: "
                f"{self._eval_accesses}"
            )


def load_benchmark(
    name: str,
    processed_dir: str | Path,
    *,
    residues: tuple[tuple[str, ...], ...] | None = None,
) -> HiddenBenchmark:
    """Load a benchmark slice as a HiddenBenchmark."""
    processed_dir = Path(processed_dir)
    meta = json.loads((processed_dir / f"benchmark_{name}.json").read_text())
    arrs = np.load(processed_dir / f"benchmark_{name}.npz", allow_pickle=False)

    sequences = arrs["sequences"].astype(str)
    graph = MutationalGraph(
        sequences=sequences,
        codes=np.arange(sequences.shape[0], dtype=np.int64),
        indptr=arrs["indptr"],
        indices=arrs["indices"],
        n_possible_neighbours=int(np.diff(arrs["indptr"]).max()),
        measured_neighbour_count=np.diff(arrs["indptr"]),
        seq_length=len(sequences[0]),
        alphabet_size=len({c for s in sequences for c in s}),
    )
    if residues is None:
        residues = tuple(tuple(r) for r in meta["residues_per_position"])

    refs = {
        label: {int(k): float(v) for k, v in dist.items()}
        for label, dist in meta["reference_endpoint_distributions"].items()
    }
    return HiddenBenchmark(
        name=name,
        sequences=sequences,
        fitness=arrs["fitness"],
        fitness_var=arrs["fitness_var"],
        graph=graph,
        residues=residues,
        reference_endpoints=refs,
        starts=meta["starts"],
        primary_model_label=meta["primary_model"],
    )
