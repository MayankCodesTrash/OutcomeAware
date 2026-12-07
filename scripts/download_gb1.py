#!/usr/bin/env python3
"""Vendor the GB1 tables into data/raw/ from the gpmap-tools source distribution."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PACKAGE = "gpmap-tools"
MEMBERS = {
    "gb1_measured.pq": "gpmap/datasets/data/gb1.pq",
    "gb1_read_counts.pq": "gpmap/datasets/raw/gb1.pq",
    "gb1_inferred_landscape.pq": "gpmap/datasets/landscapes/gb1.pq",
}
ROLES = {
    "gb1_measured.pq": "measured (y, y_var) ground truth",
    "gb1_read_counts.pq": "measured read counts (input, selected)",
    "gb1_inferred_landscape.pq": (
        "INFERRED complete 20^4 landscape - NOT experimental truth, "
        "vendored only for provenance comparison"
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw", type=Path)
    ap.add_argument("--version", default=None, help="pin a gpmap-tools version")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    spec = PACKAGE if args.version is None else f"{PACKAGE}=={args.version}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        print(f"[1/3] downloading {spec} sdist ...", flush=True)
        proc = subprocess.run(
            [
                sys.executable, "-m", "pip", "download", spec,
                "--no-deps", "--no-binary", ":all:", "-d", str(tmp),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n", file=sys.stderr)
            print(
                "\nFAILED to download the sdist. If this is a network restriction, "
                "follow the manual procedure in this script's docstring.",
                file=sys.stderr,
            )
            return 1

        sdists = sorted(tmp.glob("gpmap_tools-*.tar.gz")) + sorted(
            tmp.glob("gpmap-tools-*.tar.gz")
        )
        if not sdists:
            print(f"no sdist found in {tmp}", file=sys.stderr)
            return 1
        sdist = sdists[0]
        version = sdist.name.split("-")[-1].removesuffix(".tar.gz")
        print(f"[2/3] extracting from {sdist.name} (version {version}) ...", flush=True)

        extracted = {}
        with tarfile.open(sdist) as tf:
            names = tf.getnames()
            root = names[0].split("/")[0]
            for dest, member in MEMBERS.items():
                full = f"{root}/{member}"
                if full not in names:
                    print(f"  MISSING member {full}", file=sys.stderr)
                    continue
                src = tf.extractfile(full)
                target = args.out / dest
                with open(target, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                extracted[dest] = member
                print(f"  {member} -> {target}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from outcomeaware.data.gb1 import sha256_file  # noqa: E402

    record = {
        "acquired_by": "scripts/download_gb1.py",
        "package": PACKAGE,
        "package_version": version,
        "package_index": "https://pypi.org/simple",
        "primary_publication": (
            "Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R (2016) "
            "Adaptation in protein fitness landscapes is facilitated by indirect "
            "paths. eLife 5:e16965. doi:10.7554/eLife.16965"
        ),
        "original_deposit": "NCBI BioProject PRJNA278685",
        "retrieval_note": (
            "Vendored from the gpmap-tools sdist because journal and docs hosts "
            "are outside this workspace's network allowlist. Redistribution, not "
            "primary deposit; re-verify before publication."
        ),
        "files": {
            dest: {
                "sdist_member": member,
                "sha256": sha256_file(args.out / dest),
                "bytes": (args.out / dest).stat().st_size,
                "role": ROLES[dest],
            }
            for dest, member in extracted.items()
        },
    }
    out_json = args.out / "ACQUISITION.json"
    out_json.write_text(json.dumps(record, indent=2, sort_keys=True))
    print(f"[3/3] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
