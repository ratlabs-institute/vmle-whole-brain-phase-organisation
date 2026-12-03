"""Full-range vMLE bandwidth sweep for the representative participant.

Evaluates runs R1 and M1 of the representative participant (design.SUBJECT) over the full
kappa grid 0.01-2.00 and the first ten candidate modes, against uniform (random-phase) and
dataset-specific circular-shift null references of 100 surrogates each, checkpointed in
chunks of five surrogates. Writes the per-run diagnostics, mode_scan.csv,
mode_intervals.csv, summary.csv and manifest.json to results/example_sweep/. compute_cohort_sweep_full.py reuses its uniform
surrogates and its R1 and M1 results.

Usage
-----
    python compute_example_sweep.py [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from analysis.hcp_data import find_runs, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.surrogates import phase_noise, random_shift
from analysis.vmle import (
    laplacian_eigenvalues,
    phase_similarity,
    resolution_ratios,
)

from design import ATLAS, ATLAS_LABEL, CONFIDENCE, SEED, SUBJECT

HERE = Path(__file__).parent


RUNS = ("R1", "M1")
KAPPAS = np.round(np.arange(0.01, 2.001, 0.01), 2)
MAX_MODES = 10
N_EIGENVALUES = 2 * MAX_MODES + 1
N_SURROGATES = 100
MIN_VALID_SURROGATES = 95
CHUNK_SIZE = 5
OUTPUT = HERE / "results" / "example_sweep"
CHECKPOINTS = OUTPUT / "checkpoints"


def _spectral_statistics(similarity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ratios = np.full((len(KAPPAS), MAX_MODES), np.nan)
    pairs = np.full_like(ratios, np.nan)
    for index, kappa in enumerate(KAPPAS):
        eigenvalues = laplacian_eigenvalues(
            similarity,
            float(kappa),
            n_values=N_EIGENVALUES,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ratios[index] = resolution_ratios(eigenvalues)[:MAX_MODES]
        pairs[index] = eigenvalues[1 : 2 * MAX_MODES : 2]
    return ratios, pairs


def _chunk_path(kind: str, start: int, stop: int) -> Path:
    return CHECKPOINTS / f"{kind}_{start:03d}_{stop - 1:03d}.npz"


def _null_chunk(
    kind: str,
    phases: np.ndarray | None,
    start: int,
    stop: int,
) -> str:
    destination = _chunk_path(kind, start, stop)
    if destination.exists():
        return str(destination)

    ratios = np.full((len(KAPPAS), stop - start, MAX_MODES), np.nan)
    pairs = np.full_like(ratios, np.nan)
    kind_code = {"random": 0, "R1_shift": 1, "M1_shift": 2}[kind]
    for column, surrogate in enumerate(range(start, stop)):
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, 20261011, kind_code, surrogate])
        )
        if kind == "random":
            values = phase_noise(ANALYSIS_TIMEPOINTS, 450, rng)
        else:
            if phases is None:
                raise RuntimeError("Time-shift chunks require observed phases.")
            values = random_shift(phases, rng)
        ratios[:, column], pairs[:, column] = _spectral_statistics(
            phase_similarity(values)
        )

    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, ratios=ratios, pairs=pairs)
    temporary.replace(destination)
    return str(destination)


def _load_null(kind: str) -> tuple[np.ndarray, np.ndarray]:
    ratio_chunks = []
    pair_chunks = []
    for start in range(0, N_SURROGATES, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, N_SURROGATES)
        with np.load(_chunk_path(kind, start, stop), allow_pickle=False) as data:
            ratio_chunks.append(data["ratios"])
            pair_chunks.append(data["pairs"])
    return np.concatenate(ratio_chunks, axis=1), np.concatenate(pair_chunks, axis=1)


def _intervals(values: np.ndarray) -> list[tuple[int | bool, float, float, int]]:
    rows = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[index - 1]:
            rows.append(
                (
                    values[start].item(),
                    float(KAPPAS[start]),
                    float(KAPPAS[index - 1]),
                    index - start,
                )
            )
            start = index
    return rows


def _evaluate(
    run: str,
    observed_ratios: np.ndarray,
    observed_pairs: np.ndarray,
    random_ratios: np.ndarray,
    shift_pairs: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    random_finite = np.isfinite(random_ratios)
    shift_finite = np.isfinite(shift_pairs)
    random_counts = random_finite.sum(axis=1)
    shift_counts = shift_finite.sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio_thresholds = np.nanquantile(random_ratios, CONFIDENCE, axis=1)
        pair_thresholds = np.nanquantile(shift_pairs, 1.0 - CONFIDENCE, axis=1)
    valid = (
        (random_counts >= MIN_VALID_SURROGATES)
        & (shift_counts >= MIN_VALID_SURROGATES)
        & np.isfinite(ratio_thresholds)
        & np.isfinite(pair_thresholds)
    )
    resolved = observed_ratios > ratio_thresholds
    organised = observed_pairs < pair_thresholds
    supported = valid & resolved & organised
    order = np.cumprod(supported, axis=1).sum(axis=1).astype(int)
    counts = supported.sum(axis=1).astype(int)

    rows = []
    for kappa_index, kappa in enumerate(KAPPAS):
        for mode_index in range(MAX_MODES):
            rows.append(
                {
                    "run": run,
                    "kappa": float(kappa),
                    "mode": mode_index + 1,
                    "random_valid_surrogates": int(
                        random_counts[kappa_index, mode_index]
                    ),
                    "shift_valid_surrogates": int(
                        shift_counts[kappa_index, mode_index]
                    ),
                    "null_valid": bool(valid[kappa_index, mode_index]),
                    "resolution_ratio": float(
                        observed_ratios[kappa_index, mode_index]
                    ),
                    "resolution_threshold": float(
                        ratio_thresholds[kappa_index, mode_index]
                    ),
                    "pair_eigenvalue": float(
                        observed_pairs[kappa_index, mode_index]
                    ),
                    "eigenvalue_threshold": float(
                        pair_thresholds[kappa_index, mode_index]
                    ),
                    "pair_resolved": bool(resolved[kappa_index, mode_index]),
                    "organised": bool(organised[kappa_index, mode_index]),
                    "supported": bool(supported[kappa_index, mode_index]),
                    "supported_pair_count": int(counts[kappa_index]),
                    "consecutive_supported_order": int(order[kappa_index]),
                }
            )
    scan = pd.DataFrame(rows)

    interval_rows = []
    for mode_index in range(MAX_MODES):
        for state, start, end, points in _intervals(supported[:, mode_index]):
            if state:
                interval_rows.append(
                    {
                        "run": run,
                        "quantity": "mode_supported",
                        "mode": mode_index + 1,
                        "value": 1,
                        "kappa_start": start,
                        "kappa_end": end,
                        "grid_points": points,
                    }
                )
    for name, values in (
        ("supported_pair_count", counts),
        ("consecutive_supported_order", order),
    ):
        for value, start, end, points in _intervals(values):
            interval_rows.append(
                {
                    "run": run,
                    "quantity": name,
                    "mode": np.nan,
                    "value": int(value),
                    "kappa_start": start,
                    "kappa_end": end,
                    "grid_points": points,
                }
            )
    intervals = pd.DataFrame(interval_rows)

    maximum_count = int(counts.max())
    maximum_order = int(order.max())
    count_locations = KAPPAS[counts == maximum_count]
    order_locations = KAPPAS[order == maximum_order]
    summary = {
        "run": run,
        "maximum_supported_pair_count": maximum_count,
        "first_kappa_at_maximum_count": float(count_locations[0]),
        "last_kappa_at_maximum_count": float(count_locations[-1]),
        "maximum_consecutive_supported_order": maximum_order,
        "first_kappa_at_maximum_order": float(order_locations[0]),
        "last_kappa_at_maximum_order": float(order_locations[-1]),
        "mode_10_supported": bool(supported[:, 9].any()),
        "first_kappa_with_valid_random_null": float(
            KAPPAS[np.flatnonzero((random_counts >= MIN_VALID_SURROGATES).all(axis=1))[0]]
        ),
    }
    return scan, intervals, summary


def main(workers: int) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    run_paths = dict(find_runs(SUBJECT))
    phases = {
        run: prepare_phase(load(run_paths[run], ATLAS))
        for run in RUNS
    }
    if any(values.shape != (ANALYSIS_TIMEPOINTS, 450) for values in phases.values()):
        raise RuntimeError("Unexpected phase-matrix dimensions.")

    observed = {}
    for run in RUNS:
        print(f"[{run}] calculating observed spectrum", flush=True)
        observed[run] = _spectral_statistics(phase_similarity(phases[run]))

    tasks = []
    for kind in ("random", "R1_shift", "M1_shift"):
        values = None if kind == "random" else phases[kind[:2]]
        for start in range(0, N_SURROGATES, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, N_SURROGATES)
            if not _chunk_path(kind, start, stop).exists():
                tasks.append((kind, values, start, stop))

    started = time.perf_counter()
    completed = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_null_chunk, *task): task
                for task in tasks
            }
            for future in as_completed(futures):
                future.result()
                completed += 1
                elapsed = time.perf_counter() - started
                remaining = elapsed / completed * (len(tasks) - completed)
                print(
                    f"[NULLS] {completed}/{len(tasks)} chunks complete "
                    f"({elapsed / 60:.1f} min elapsed, "
                    f"{remaining / 60:.1f} min remaining)",
                    flush=True,
                )
    else:
        print("[NULLS] all checkpoint chunks already complete", flush=True)

    random_ratios, _ = _load_null("random")
    scans = []
    intervals = []
    summaries = []
    for run in RUNS:
        _, shift_pairs = _load_null(f"{run}_shift")
        scan, run_intervals, summary = _evaluate(
            run,
            *observed[run],
            random_ratios,
            shift_pairs,
        )
        scans.append(scan)
        intervals.append(run_intervals)
        summaries.append(summary)
        np.savez_compressed(
            OUTPUT / f"{run}_diagnostics.npz",
            kappas=KAPPAS,
            observed_ratios=observed[run][0],
            observed_pair_eigenvalues=observed[run][1],
            random_resolution_ratios=random_ratios,
            shift_pair_eigenvalues=shift_pairs,
        )

    scan = pd.concat(scans, ignore_index=True)
    scan.to_csv(OUTPUT / "mode_scan.csv", index=False)
    pd.concat(intervals, ignore_index=True).to_csv(
        OUTPUT / "mode_intervals.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(OUTPUT / "summary.csv", index=False)
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "analysis": "extended representative-participant vMLE sweep",
                "subject": SUBJECT,
                "runs": list(RUNS),
                "atlas_label": ATLAS_LABEL,
                "atlas": ATLAS,
                "kappa_start": float(KAPPAS[0]),
                "kappa_end": float(KAPPAS[-1]),
                "kappa_step": 0.01,
                "maximum_modes": MAX_MODES,
                "surrogates_per_null": N_SURROGATES,
                "confidence": CONFIDENCE,
                "minimum_valid_surrogates": MIN_VALID_SURROGATES,
                "seed": SEED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be positive")
    main(arguments.workers)
