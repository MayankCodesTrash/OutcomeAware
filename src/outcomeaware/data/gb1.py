"""GB1 four-site combinatorial fitness landscape loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: Wild-type residues at the four varied GB1 positions (V39, D40, G41, V54).
GB1_WILD_TYPE = "VDGV"

#: Positions varied in the Wu et al. (2016) experiment, in sequence order.
GB1_POSITIONS = ("V39", "D40", "G41", "V54")

#: The 20 proteinogenic amino acids, in a fixed canonical order.  Encoding
#: depends on this order, so it must never be re-sorted.
AA_ALPHABET = tuple("ACDEFGHIKLMNPQRSTVWY")

GB1_SEQ_LENGTH = 4


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, for the provenance manifest."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


@dataclass
class GB1Data:
    """Measured GB1 landscape."""

    sequences: np.ndarray
    y: np.ndarray
    y_var: np.ndarray
    counts: pd.DataFrame | None
    source: dict

    def __len__(self) -> int:
        return int(self.sequences.shape[0])

    @property
    def y_sigma(self) -> np.ndarray:
        """Measurement standard deviation of `y`."""
        return np.sqrt(self.y_var)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {"sequence": self.sequences, "y": self.y, "y_var": self.y_var}
        ).set_index("sequence")
        if self.counts is not None:
            df = df.join(self.counts, how="left")
        return df

    def wild_type_index(self) -> int:
        hits = np.flatnonzero(self.sequences == GB1_WILD_TYPE)
        if hits.size != 1:
            raise ValueError(
                f"expected exactly one wild-type row {GB1_WILD_TYPE!r}, found {hits.size}"
            )
        return int(hits[0])


def load_gb1(
    data_path: str | Path,
    raw_path: str | Path | None = None,
    *,
    expect_measured_rows: int | None = 149_361,
) -> GB1Data:
    """Load the MEASURED GB1 table (and optionally its read counts)."""
    data_path = Path(data_path)
    df = pd.read_parquet(data_path)

    if df.shape[0] == 20**GB1_SEQ_LENGTH:
        raise ValueError(
            f"{data_path} has {df.shape[0]} rows, i.e. the complete 20^4 space. "
            "This is the INFERRED landscape, not measured data. Use "
            "load_inferred_landscape() if you really want it; it must never be "
            "used as experimental ground truth."
        )
    missing = {"y", "y_var"} - set(df.columns)
    if missing:
        raise ValueError(f"{data_path} is missing required column(s): {sorted(missing)}")
    if expect_measured_rows is not None and df.shape[0] != expect_measured_rows:
        raise ValueError(
            f"{data_path} has {df.shape[0]} rows; expected {expect_measured_rows} "
            "measured genotypes. Verify the source before continuing."
        )

    sequences = np.asarray(df.index.astype(str))
    _validate_sequences(sequences)

    y = np.asarray(df["y"], dtype=np.float64)
    y_var = np.asarray(df["y_var"], dtype=np.float64)

    counts = None
    if raw_path is not None:
        raw = pd.read_parquet(raw_path)
        missing = {"input", "selected"} - set(raw.columns)
        if missing:
            raise ValueError(f"{raw_path} is missing column(s): {sorted(missing)}")
        counts = raw.reindex(sequences)
        counts.index.name = "sequence"

    source = {
        "role": "measured",
        "primary_publication": (
            "Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R (2016) eLife 5:e16965, "
            "doi:10.7554/eLife.16965"
        ),
        "original_deposit": "NCBI BioProject PRJNA278685",
        "redistributor": "gpmap-tools 0.4.2 (PyPI sdist), gpmap/datasets/",
        "redistribution_note": (
            "Obtained from the gpmap-tools source distribution because the "
            "workspace network allowlist permits package registries but not "
            "journal or docs hosts. Values should be re-verified against the "
            "eLife supplementary file before any publication."
        ),
        "files": {},
    }
    source["files"]["measured"] = {
        "path": str(data_path),
        "sha256": sha256_file(data_path),
        "rows": int(df.shape[0]),
        "columns": {
            "y": "log enrichment ratio relative to wild type VDGV (natural log)",
            "y_var": "measurement variance of y, from sequencing counting statistics",
        },
    }
    if raw_path is not None:
        source["files"]["read_counts"] = {
            "path": str(raw_path),
            "sha256": sha256_file(raw_path),
            "rows": int(pd.read_parquet(raw_path).shape[0]),
            "columns": {
                "input": "read count in the unselected input library",
                "selected": "read count after selection",
            },
        }
    return GB1Data(
        sequences=sequences, y=y, y_var=y_var, counts=counts, source=source
    )


def load_inferred_landscape(path: str | Path) -> pd.DataFrame:
    """Load the INFERRED 160,000-row landscape."""
    df = pd.read_parquet(Path(path))
    df.attrs["role"] = "inferred"
    df.attrs["warning"] = "Reconstructed landscape; not experimental measurement."
    return df


def _validate_sequences(sequences: np.ndarray) -> None:
    if sequences.size == 0:
        raise ValueError("no sequences loaded")
    lengths = {len(s) for s in sequences}
    if lengths != {GB1_SEQ_LENGTH}:
        raise ValueError(f"expected all sequences length {GB1_SEQ_LENGTH}, saw {sorted(lengths)}")
    allowed = set(AA_ALPHABET)
    bad = {c for s in sequences for c in s} - allowed
    if bad:
        raise ValueError(f"sequences contain characters outside the amino-acid alphabet: {sorted(bad)}")
    if np.unique(sequences).size != sequences.size:
        raise ValueError("duplicate sequence identifiers present")


def write_manifest(data: GB1Data, path: str | Path, extra: dict | None = None) -> None:
    """Write the provenance manifest to JSON."""
    payload = dict(data.source)
    payload["measured_genotypes"] = len(data)
    payload["complete_space_size"] = 20**GB1_SEQ_LENGTH
    payload["wild_type"] = GB1_WILD_TYPE
    payload["positions"] = list(GB1_POSITIONS)
    payload["alphabet"] = "".join(AA_ALPHABET)
    payload["license_note"] = (
        "Underlying measurements are from an eLife (CC BY 4.0) article; "
        "gpmap-tools is distributed under its own open-source license. "
        "Redistribution terms must be confirmed before any data release."
    )
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True))
