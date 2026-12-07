# OutcomeAware

Evolutionary traffic-guided active learning for protein fitness landscapes.

Given a budget of a few hundred fitness assays out of thousands of variants,
which variants should be measured so that the predicted distribution of
evolutionary **endpoints** (the local optima an adaptive walk ends at) is as
accurate as possible? OutcomeAware scores each candidate by the traffic-weighted
reduction in posterior variance of the fitness differences that route the walk,
where traffic is the posterior-estimated probability that the walk traverses
each mutational edge. It is compared with adapted Bayesian Algorithm Execution
baselines (InfoBAX-Path, PS-BAX-Path), max-variance sampling, random selection
and a permuted-traffic control, on the GB1 protein landscape.

The write-up (methods, results, limitations, AI-use note) is the accompanying
PDF report. This repository holds the code and the archived raw results.

## Requirements

- Python 3.11 or newer (tested on 3.11 and 3.14)
- `numpy>=2.0`, `scipy>=1.11`, `PyYAML>=6.0`
- `matplotlib>=3.8` (figures only) and `pytest>=7.0` (tests only)

No GPU, network access, API keys or accounts are needed.

## Setup

```bash
git clone <repository-url>
cd OutcomeAware
python -m venv .venv && source .venv/bin/activate   # optional
python -m pip install -r requirements.txt
```

## Reproducing the results

| Command | What it does | Runtime |
|---|---|---|
| `python run.py` | fresh demo: 6 methods, 1 seed, k8 benchmark | ~1.5 min |
| `python run.py --mode results` | print the archived statistics (no rerun) | ~2 s |
| `python run.py --mode primary` | main benchmark: 20 seeds, 120 arms | ~36 min |
| `python run.py --mode robustness` | k6 landscape, 3 other starts, 90 arms | ~8 min |
| `python run.py --mode matched-budget` | matched information budget, 90 arms | ~8 min |
| `python run.py --mode reference-traffic` | exact-traffic diagnostic, 30 arms | ~4 min |
| `python run.py --mode scaling` | nested scaling pilot, 60 arms | ~8 min |
| `python run.py --mode diagnostics` | posterior and traffic fidelity | ~5 min |
| `python run.py --mode all` | everything above | ~70 min |
| `python -m pytest -q` | 167 automated tests | ~30 s |
| `python verify.py` | check archived results without rerunning | seconds |

`python run.py --help` lists every mode and option. The demo writes to
`outputs/`. The experiment modes write to `results/` and reuse any per-arm file
already in `results/<experiment>/runs/`, recomputing only missing arms, so with
the archived records in place they re-derive the statistics and figures without
repeating the simulations. To recompute an experiment from scratch (the runtimes
above), delete its `runs/` folder first or run in a fresh copy of the repository.

`verify.py` checks dataset integrity and checksums, graph construction, arm and
acquisition counts, paired initial observations, exact recomputation of the AUC
metric, and reproduction of the reported means and Holm-corrected p-values from
the raw per-arm records. It exits non-zero on any failure.

Two small diagnostic scripts probe the acquisition score on synthetic
landscapes: `python scripts/gatekeeper_probe.py` and
`python scripts/convergence_probe.py`.

## Reproducibility notes

- Every arm is determined by `(method, budget, seed)`. Seeds are derived with
  `zlib.crc32`, not Python's salted `hash()`, and arms rerun in fresh
  interpreters give bit-identical results.
- Seed blocks: primary 52000-52019; robustness 61000-61004 / 61100-61104 /
  61200-61204; scaling pilot 71000-71002 per landscape.
- Each `results/*/frozen_protocol.json` records the configuration and source
  hashes at run time. Re-running a script rewrites its `frozen_at` timestamp
  (a known quirk); the configuration and hashes are unaffected. Code comments
  and docstrings were shortened after the experiments were run; no executable
  code was changed.
- One optional extension (k8 reference traffic) was stopped early and its single
  completed arm is kept in `results/phase3b_oracle_traffic/incomplete_arms/`,
  excluded from every reported statistic.

## Repository layout

```
run.py, verify.py        entry points
src/outcomeaware/        the package
  data/                  landscape loading, mutation graph
  models/                Bayesian pairwise fitness model
  evolution/             adaptive walk, endpoint DP, edge traffic
  acquisition/           scoring, methods, BAX baselines, engine
  experiments/           protocol, metrics, endpoint posterior
scripts/                 experiment runners, analyses, figures, probes
configs/                 frozen YAML configurations
data/processed/          complete measured GB1 slices
results/                 archived per-arm records, statistics, figures
tests/                   automated tests
```

## Data and license

GB1 measurements: Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R (2016),
*Adaptation in protein fitness landscapes is facilitated by indirect paths*,
eLife 5:e16965, CC BY 4.0. `data/processed/` holds derived, fully measured
restricted slices (no imputation), not the full 160,000-variant dataset. Code is
MIT (see `LICENSE`); the dataset remains under its own terms, and anyone
redistributing it should confirm those terms independently.

## References

- Neiswanger, Wang & Ermon (2021). Bayesian Algorithm Execution. ICML.
- Cheng, Astudillo, Desautels & Yue (2024). Practical Bayesian Algorithm
  Execution via Posterior Sampling. NeurIPS.
