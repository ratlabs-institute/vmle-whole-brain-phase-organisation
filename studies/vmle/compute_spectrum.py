"""Laplacian eigenvalue spectrum of every dataset across the bandwidth sweep.

For each of the 177 participants and 8 runs, computes the 2 * MAX_MODES non-trivial
eigenvalues of the vMLE graph Laplacian at every kappa in design.KAPPAS (0.01 to 2.00),
with participants processed in parallel. Writes observed_spectra.npy (participants x runs
x kappas x eigenvalues), kappas.npy, subjects.json and manifest.json to
results/spectrum/, read by figure_spectrum.py. The null references are computed by
compute_spectrum_random_null.py and compute_spectrum_shift_null.py.

Usage
-----
    python compute_spectrum.py
"""

from __future__ import annotations

import os

# Must run before numpy is imported anywhere: each worker already runs in
# its own process, so BLAS must not also multithread within each one.
for _threads_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_threads_variable, "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from analysis.hcp_data import find_subjects

from design import ATLAS, ATLAS_LABEL, KAPPAS, MAX_MODES, RESULTS

STUDY = Path(__file__).parent

N_VALUES = 2 * MAX_MODES
GROUP_DIR = RESULTS / "spectrum"
RUN_LABELS = ["R1", "R2", "R3", "R4", "M1", "M2", "M3", "M4"]
CONDITIONS = {label: ("rest" if label.startswith("R") else "movie") for label in RUN_LABELS}


def _subject_spectra(subject: str) -> np.ndarray:
    """Return this subject's (run, kappa, eigenvalue) observed spectrum array."""
    from analysis.hcp_data import find_runs, load
    from analysis.narrowband import prepare_phase
    from analysis.vmle import laplacian_eigenvalues, phase_similarity

    run_paths = dict(find_runs(subject))
    spectra = np.empty((len(RUN_LABELS), len(KAPPAS), N_VALUES))
    for run_index, run_label in enumerate(RUN_LABELS):
        phase = prepare_phase(load(run_paths[run_label], ATLAS))
        similarity = phase_similarity(phase)
        for kappa_index, kappa in enumerate(KAPPAS):
            spectra[run_index, kappa_index] = laplacian_eigenvalues(
                similarity, float(kappa), n_values=N_VALUES
            )
    return spectra


def main(max_workers: int | None = None) -> None:
    GROUP_DIR.mkdir(parents=True, exist_ok=True)
    subjects = find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 complete participants, found {len(subjects)}.")
    print(
        f"Group spectrum for {len(subjects)} participants, {len(RUN_LABELS)} runs, "
        f"{len(KAPPAS)} kappas, {N_VALUES} eigenvalues.",
        flush=True,
    )

    spectra = np.empty((len(subjects), len(RUN_LABELS), len(KAPPAS), N_VALUES))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_subject_spectra, subject): index for index, subject in enumerate(subjects)}
        completed = 0
        for future in as_completed(futures):
            index = futures[future]
            spectra[index] = future.result()
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == len(subjects):
                elapsed = (time.perf_counter() - started) / 60
                remaining = elapsed / completed * (len(subjects) - completed)
                print(
                    f"  {completed}/{len(subjects)} participants "
                    f"({elapsed:.1f} min elapsed, {remaining:.1f} min remaining)",
                    flush=True,
                )

    np.save(GROUP_DIR / "observed_spectra.npy", spectra)
    np.save(GROUP_DIR / "kappas.npy", np.asarray(KAPPAS))
    (GROUP_DIR / "subjects.json").write_text(json.dumps(subjects, indent=2) + "\n")
    (GROUP_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "participants": len(subjects),
                "runs": RUN_LABELS,
                "conditions": CONDITIONS,
                "atlas_label": ATLAS_LABEL,
                "max_modes": MAX_MODES,
                "n_values": N_VALUES,
                "n_kappas": len(KAPPAS),
                "kappa_range": [float(KAPPAS[0]), float(KAPPAS[-1])],
            },
            indent=2,
        )
        + "\n"
    )
    print("Group spectrum sweep complete.", flush=True)


if __name__ == "__main__":
    main()
