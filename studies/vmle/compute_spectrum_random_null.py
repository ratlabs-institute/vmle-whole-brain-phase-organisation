"""Uniform (random-phase) null reference for the eigenvalue spectrum.

Independent uniform random phases carry no structure, so this null depends only on the
dataset shape (timepoints, regions), taken from the representative participant's R1 run,
and is the same for every participant, run and condition. Computes N_SURROGATES draws,
each swept across the same kappa grid as compute_spectrum.py, and writes
results/random_phase_null.npy (surrogates x kappas x eigenvalues) and its manifest, read
by figure_spectrum.py.

Usage
-----
    python compute_spectrum_random_null.py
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

from design import ATLAS, KAPPAS, MAX_MODES, N_SURROGATES, RESULTS, SEED, SUBJECT

STUDY = Path(__file__).parent

N_VALUES = 2 * MAX_MODES


def _surrogate_sweep(seed_index: int, timepoints: int, regions: int) -> np.ndarray:
    from analysis.surrogates import phase_noise
    from analysis.vmle import laplacian_eigenvalues, phase_similarity

    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed_index]))
    similarity = phase_similarity(phase_noise(timepoints, regions, rng))
    sweep = np.empty((len(KAPPAS), N_VALUES))
    for index, kappa in enumerate(KAPPAS):
        sweep[index] = laplacian_eigenvalues(similarity, float(kappa), n_values=N_VALUES)
    return sweep


def main(max_workers: int | None = None) -> None:
    from analysis.hcp_data import find_runs, load
    from analysis.narrowband import prepare_phase

    run_paths = dict(find_runs(SUBJECT))
    phase = prepare_phase(load(run_paths["R1"], ATLAS))
    timepoints, regions = phase.shape
    print(f"Random-phase null: {N_SURROGATES} surrogates, shape ({timepoints}, {regions}).", flush=True)

    spectra = np.empty((N_SURROGATES, len(KAPPAS), N_VALUES))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_surrogate_sweep, index, timepoints, regions): index
            for index in range(N_SURROGATES)
        }
        completed = 0
        for future in as_completed(futures):
            index = futures[future]
            spectra[index] = future.result()
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == N_SURROGATES:
                elapsed = (time.perf_counter() - started) / 60
                print(f"  {completed}/{N_SURROGATES} surrogates ({elapsed:.1f} min elapsed)", flush=True)

    np.save(RESULTS / "random_phase_null.npy", spectra)
    (RESULTS / "random_phase_null_manifest.json").write_text(
        json.dumps(
            {
                "n_surrogates": N_SURROGATES,
                "timepoints": timepoints,
                "regions": regions,
                "max_modes": MAX_MODES,
                "n_values": N_VALUES,
                "seed": SEED,
            },
            indent=2,
        )
        + "\n"
    )
    print("Random-phase null complete.", flush=True)


if __name__ == "__main__":
    main()
