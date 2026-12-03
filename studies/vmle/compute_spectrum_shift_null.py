"""Circular-shift null reference for the eigenvalue spectrum figure.

Unlike the uniform null (compute_spectrum_random_null.py), the circular-shift null is
specific to each dataset, so its surrogates are generated from every participant's own
data. As a visual reference for figure_spectrum.py (the per-dataset test against this null
is part of compute_cohort_sweep_full.py), it uses a reduced design:

- one run per condition (R1 for rest, M1 for movie);
- 20 surrogates per dataset rather than 100;
- a coarser kappa grid (steps of 0.05) that includes the four representative kappas
  (0.25, 0.50, 1.00, 2.00).

Each dataset's spectrum is averaged over its surrogates; results/spectrum/shift_null.npz
holds the mean and s.d. of these over participants, per condition, with a manifest.

Usage
-----
    python compute_spectrum_shift_null.py
"""

from __future__ import annotations

import os

for _threads_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_threads_variable, "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from design import ATLAS, MAX_MODES, SEED

STUDY = Path(__file__).parent

N_SURROGATES = 20
REPRESENTATIVE_KAPPAS = [0.25, 0.50, 1.00, 2.00]
NULL_KAPPAS = np.union1d(
    np.round(np.arange(0.01, 2.001, 0.05), 2),
    REPRESENTATIVE_KAPPAS,
)
N_VALUES = 2 * MAX_MODES
CONDITION_RUNS = {"rest": "R1", "movie": "M1"}

RESULTS = STUDY / "results" / "spectrum"


def _dataset_shift_spectra(subject: str, run: str, seed_index: int) -> np.ndarray:
    """Return this dataset's (surrogate, kappa, eigenvalue) shift-null spectra."""
    from analysis.hcp_data import find_runs, load
    from analysis.narrowband import prepare_phase
    from analysis.surrogates import random_shift
    from analysis.vmle import laplacian_eigenvalues, phase_similarity

    run_paths = dict(find_runs(subject))
    phases = prepare_phase(load(run_paths[run], ATLAS))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed_index]))

    spectra = np.empty((N_SURROGATES, len(NULL_KAPPAS), N_VALUES))
    for surrogate in range(N_SURROGATES):
        shifted = random_shift(phases, rng)
        similarity = phase_similarity(shifted)
        for kappa_index, kappa in enumerate(NULL_KAPPAS):
            spectra[surrogate, kappa_index] = laplacian_eigenvalues(
                similarity, float(kappa), n_values=N_VALUES
            )
    return spectra.mean(axis=0)


def main(max_workers: int | None = None) -> None:
    from analysis.hcp_data import find_subjects

    RESULTS.mkdir(parents=True, exist_ok=True)
    subjects = find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 participants, found {len(subjects)}.")
    print(
        f"Group shift-null: {len(subjects)} participants, 1 run/condition, "
        f"{N_SURROGATES} surrogates, {len(NULL_KAPPAS)} kappas.",
        flush=True,
    )

    per_dataset = {
        condition: np.empty((len(subjects), len(NULL_KAPPAS), N_VALUES))
        for condition in CONDITION_RUNS
    }

    jobs = [
        (condition, subject_index, subject, run)
        for condition, run in CONDITION_RUNS.items()
        for subject_index, subject in enumerate(subjects)
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_dataset_shift_spectra, subject, run, index): (condition, subject_index)
            for index, (condition, subject_index, subject, run) in enumerate(jobs)
        }
        completed = 0
        for future in as_completed(futures):
            condition, subject_index = futures[future]
            per_dataset[condition][subject_index] = future.result()
            completed += 1
            if completed == 1 or completed % 20 == 0 or completed == len(jobs):
                elapsed = (time.perf_counter() - started) / 60
                remaining = elapsed / completed * (len(jobs) - completed)
                print(
                    f"  {completed}/{len(jobs)} datasets "
                    f"({elapsed:.1f} min elapsed, {remaining:.1f} min remaining)",
                    flush=True,
                )

    null_mean = {c: per_dataset[c].mean(axis=0) for c in CONDITION_RUNS}
    null_std = {c: per_dataset[c].std(axis=0) for c in CONDITION_RUNS}

    np.savez(
        RESULTS / "shift_null.npz",
        kappas=NULL_KAPPAS,
        rest_mean=null_mean["rest"],
        rest_std=null_std["rest"],
        movie_mean=null_mean["movie"],
        movie_std=null_std["movie"],
    )
    (RESULTS / "shift_null_manifest.json").write_text(
        json.dumps(
            {
                "participants": len(subjects),
                "runs_per_condition": CONDITION_RUNS,
                "n_surrogates": N_SURROGATES,
                "n_kappas": len(NULL_KAPPAS),
                "kappa_range": [float(NULL_KAPPAS[0]), float(NULL_KAPPAS[-1])],
                "note": (
                    "Reduced design: one representative run per condition, "
                    "20 surrogates, coarse kappa grid. See module docstring."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {RESULTS / 'shift_null.npz'}", flush=True)


if __name__ == "__main__":
    main()
