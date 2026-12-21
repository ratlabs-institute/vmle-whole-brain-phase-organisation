"""Functional connectivity and brain-state similarity, for every participant and run (Appendix B).

Two measures are computed on the narrowband signals of each run: the Pearson correlation of
the activity and the Fisher-Lee circular correlation of the phase. Each is computed in two
domains:

- region (functional connectivity): correlation between regions over time. Regions are
  aligned across participants, so the matrices are also averaged over participants within
  each run, and over participants and runs within each condition.
- timepoint (brain-state similarity): correlation between timepoints over regions.
  Timepoints are not aligned across participants or runs, so these matrices are only
  summarised per run.

Each matrix is summarised by the mean, s.d. and mean absolute value of its off-diagonal
entries, and by the fraction of entries above the 95th percentile of a null distribution
from 100 circular shifts of each region's signal.

Writes to results/:
    region_dataset_summary.csv       one row per participant, run and measure
    region_pooled_summary.csv        one row per run or condition and measure
    region/*_mean.npy, *_std.npy     the averaged region matrices and their s.d. over participants
    timepoint_dataset_summary.csv    one row per participant, run and measure

Takes several hours; jobs run in parallel processes.

Usage
-----
    python compute_connectivity.py [region|timepoint|all] [--workers N]
"""

from __future__ import annotations

import os

# Must run before numpy is imported anywhere: each job already runs in its
# own worker process, so BLAS must not also multithread within each one.
for _threads_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_threads_variable, "1")

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import hcp_data, narrowband
from analysis.correlation import fisher_lee_correlation, pearson_correlation
from analysis.surrogates import slide

RESULTS_ROOT = Path(__file__).with_name("results")
REGION_DIR = RESULTS_ROOT / "region"
METHODS = {
    "correlation": pearson_correlation,
    "fisher": fisher_lee_correlation,
}
CONDITIONS = {
    "rest": ["R1", "R2", "R3", "R4"],
    "movie": ["M1", "M2", "M3", "M4"],
}
ANALYSIS_TIMEPOINTS = narrowband.ANALYSIS_TIMEPOINTS
HISTOGRAM_BINS = 100_000
CONFIDENCE = 0.95
N_NULL = 100  # the 95th-percentile threshold is stable by about 50 shifts
BASE_SEED = 0


def stable_rng(*parts: str) -> np.random.Generator:
    """Return a deterministic generator independent of processing order."""
    key = "|".join((str(BASE_SEED), *map(str, parts))).encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed)


def off_diagonal(matrix: np.ndarray) -> np.ndarray:
    """Return the flattened off-diagonal entries of a square matrix."""
    return matrix[~np.eye(len(matrix), dtype=bool)]


def update_histogram(counts: np.ndarray, matrix: np.ndarray) -> None:
    """Accumulate absolute off-diagonal entries in a histogram on [0, 1]."""
    values = np.abs(off_diagonal(matrix))
    indices = np.minimum((values * len(counts)).astype(np.int64), len(counts) - 1)
    counts += np.bincount(indices, minlength=len(counts))


def histogram_quantile(counts: np.ndarray, quantile: float) -> float:
    """Return a quantile from a histogram spanning [0, 1]."""
    cumulative = np.cumsum(counts) / counts.sum()
    return float((np.searchsorted(cumulative, quantile) + 1) / len(counts))


def matrix_summary(matrix: np.ndarray, threshold: float) -> dict[str, float]:
    """Return global descriptive statistics for one observed matrix."""
    values = off_diagonal(matrix)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "mean_absolute": float(np.abs(values).mean()),
        "threshold": float(threshold),
        "fraction_above_threshold": float((np.abs(values) > threshold).mean()),
    }


def _dataset_null_summaries(
    activity: np.ndarray,
    phase: np.ndarray,
    observed: dict[str, np.ndarray],
    domain: str,
    n_null: int,
    rng: np.random.Generator,
    null_sums: tuple[dict[str, np.ndarray], ...] = (),
) -> dict[str, dict[str, float]]:
    """
    Compare one dataset with independently shifted regional signals.

    ``null_sums`` are zero or more group-level accumulators to update with
    this dataset's null matrices (e.g. one pooling across a whole condition,
    one pooling just this run), so group-level pooling at several
    granularities can share the same null draws instead of recomputing them.
    """
    histograms = {method: np.zeros(HISTOGRAM_BINS, dtype=np.int64) for method in METHODS}
    inputs = {"correlation": activity, "fisher": phase}

    for null_index in range(n_null):
        shifts = rng.integers(ANALYSIS_TIMEPOINTS, size=activity.shape[1])
        for method, measure in METHODS.items():
            shifted = slide(inputs[method], shifts)
            null_matrix = measure(shifted if domain == "region" else shifted.T)
            update_histogram(histograms[method], null_matrix)
            for null_sum in null_sums:
                if method not in null_sum:
                    null_sum[method] = np.zeros((n_null, *null_matrix.shape), dtype=np.float64)
                null_sum[method][null_index] += null_matrix

    return {
        method: matrix_summary(matrix, histogram_quantile(histograms[method], CONFIDENCE))
        for method, matrix in observed.items()
    }


def _group_threshold(null_sum: dict[str, np.ndarray], method: str, n_datasets: int) -> float:
    """Return the group-pooled null threshold from an accumulated null sum."""
    group_hist = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
    for null_total in null_sum[method]:
        update_histogram(group_hist, null_total / n_datasets)
    return histogram_quantile(group_hist, CONFIDENCE)


def analyse_region_condition_atlas(
    condition: str,
    runs: list[str],
    atlas: str,
    subjects: list[str],
) -> tuple[list[dict], list[dict]]:
    """Analyse and hierarchically pool one regional condition and atlas."""
    label = hcp_data.atlas_label(atlas)
    started = time.perf_counter()
    rows: list[dict] = []
    run_sum: dict[tuple[str, str], np.ndarray] = {}
    run_sumsq: dict[tuple[str, str], np.ndarray] = {}
    subject_sum: dict[str, np.ndarray] = {}
    subject_sumsq: dict[str, np.ndarray] = {}
    group_null_sum: dict[str, np.ndarray] = {}
    run_null_sums: dict[str, dict[str, np.ndarray]] = {run_label: {} for run_label in runs}

    for subject_index, subject in enumerate(subjects, start=1):
        paths = dict(hcp_data.find_runs(subject))
        subject_runs: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}

        for run_label in runs:
            activity, phase = narrowband.prepare(hcp_data.load(paths[run_label], atlas))
            inputs = {"correlation": activity, "fisher": phase}
            observed = {method: measure(inputs[method]) for method, measure in METHODS.items()}

            for method, matrix in observed.items():
                key = (run_label, method)
                if key not in run_sum:
                    run_sum[key] = np.zeros_like(matrix)
                    run_sumsq[key] = np.zeros_like(matrix)
                run_sum[key] += matrix
                run_sumsq[key] += matrix * matrix
                subject_runs[method].append(matrix)

            summaries = _dataset_null_summaries(
                activity, phase, observed, "region", N_NULL,
                stable_rng("region", condition, label, subject, run_label),
                (group_null_sum, run_null_sums[run_label]),
            )
            for method, summary in summaries.items():
                rows.append(
                    {
                        "subject": subject,
                        "condition": condition,
                        "run": run_label,
                        "atlas_label": label,
                        "method": method,
                        "n_timepoints": ANALYSIS_TIMEPOINTS,
                        "n_null": N_NULL,
                        **summary,
                    }
                )

        for method, matrices in subject_runs.items():
            subject_matrix = np.mean(matrices, axis=0)
            if method not in subject_sum:
                subject_sum[method] = np.zeros_like(subject_matrix)
                subject_sumsq[method] = np.zeros_like(subject_matrix)
            subject_sum[method] += subject_matrix
            subject_sumsq[method] += subject_matrix * subject_matrix

        if subject_index == 1 or subject_index % 10 == 0 or subject_index == len(subjects):
            elapsed = (time.perf_counter() - started) / 60
            print(
                f"  region {condition} {label}: {subject_index}/{len(subjects)} "
                f"participants ({elapsed:.1f} min)",
                flush=True,
            )

    pooled_rows = []
    for (run_label, method), total in run_sum.items():
        mean = total / len(subjects)
        std = np.sqrt(np.maximum(run_sumsq[(run_label, method)] / len(subjects) - mean * mean, 0))
        np.save(REGION_DIR / f"{run_label}_{label}_{method}_mean.npy", mean)
        np.save(REGION_DIR / f"{run_label}_{label}_{method}_std.npy", std)

        threshold = _group_threshold(run_null_sums[run_label], method, len(subjects))
        pooled_rows.append(
            {
                "condition": condition,
                "run": run_label,
                "atlas_label": label,
                "method": method,
                "n_subjects": len(subjects),
                "runs_per_subject": 1,
                "n_null": N_NULL,
                **matrix_summary(mean, threshold),
                "mean_between_subject_std": float(off_diagonal(std).mean()),
                "std_between_subject_std": float(off_diagonal(std).std()),
            }
        )

    n_datasets = len(subjects) * len(runs)
    for method in METHODS:
        mean = subject_sum[method] / len(subjects)
        std = np.sqrt(np.maximum(subject_sumsq[method] / len(subjects) - mean * mean, 0))
        np.save(REGION_DIR / f"{condition}_{label}_{method}_mean.npy", mean)
        np.save(REGION_DIR / f"{condition}_{label}_{method}_std.npy", std)

        threshold = _group_threshold(group_null_sum, method, n_datasets)
        pooled_rows.append(
            {
                "condition": condition,
                "run": "all",
                "atlas_label": label,
                "method": method,
                "n_subjects": len(subjects),
                "runs_per_subject": len(runs),
                "n_null": N_NULL,
                **matrix_summary(mean, threshold),
                "mean_between_subject_std": float(off_diagonal(std).mean()),
                "std_between_subject_std": float(off_diagonal(std).std()),
            }
        )

    return rows, pooled_rows


def run_region(max_workers: int | None = None) -> None:
    """Run the complete region-domain analysis.

    Each (condition, atlas) combination is independent, so they run in
    parallel processes; ``max_workers`` defaults to one per available core.
    """
    subjects = hcp_data.find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 complete participants, found {len(subjects)}")
    REGION_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Region-domain analysis for {len(subjects)} participants.", flush=True)

    jobs = [
        (condition, runs, atlas, hcp_data.atlas_label(atlas))
        for atlas in hcp_data.ATLASES
        for condition, runs in CONDITIONS.items()
    ]
    all_rows, all_pooled_rows = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(analyse_region_condition_atlas, condition, runs, atlas, subjects): (
                condition, label,
            )
            for condition, runs, atlas, label in jobs
        }
        for future in as_completed(futures):
            condition, label = futures[future]
            rows, pooled_rows = future.result()
            all_rows.extend(rows)
            all_pooled_rows.extend(pooled_rows)
            print(f"  done: region {condition} {label}", flush=True)

    pd.DataFrame(all_rows).to_csv(RESULTS_ROOT / "region_dataset_summary.csv", index=False)
    pd.DataFrame(all_pooled_rows).to_csv(RESULTS_ROOT / "region_pooled_summary.csv", index=False)
    print("Region-domain analysis complete.", flush=True)


def analyse_timepoint_run_atlas(
    run_label: str,
    atlas: str,
    subjects: list[str],
) -> list[dict]:
    """Analyse all dataset-specific timepoint matrices for one run and atlas."""
    label = hcp_data.atlas_label(atlas)
    condition = "rest" if run_label.startswith("R") else "movie"
    started = time.perf_counter()
    rows: list[dict] = []

    for subject_index, subject in enumerate(subjects, start=1):
        path = dict(hcp_data.find_runs(subject))[run_label]
        activity, phase = narrowband.prepare(hcp_data.load(path, atlas))
        inputs = {"correlation": activity, "fisher": phase}
        observed = {method: measure(inputs[method].T) for method, measure in METHODS.items()}
        summaries = _dataset_null_summaries(
            activity, phase, observed, "timepoint", N_NULL,
            stable_rng("timepoint", label, subject, run_label),
        )
        for method, summary in summaries.items():
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "run": run_label,
                    "atlas_label": label,
                    "method": method,
                    "n_timepoints": ANALYSIS_TIMEPOINTS,
                    "n_null": N_NULL,
                    **summary,
                }
            )

        if subject_index == 1 or subject_index % 10 == 0 or subject_index == len(subjects):
            elapsed = (time.perf_counter() - started) / 60
            print(
                f"  timepoint {run_label} {label}: {subject_index}/{len(subjects)} "
                f"participants ({elapsed:.1f} min)",
                flush=True,
            )

    return rows


def run_timepoint(max_workers: int | None = None) -> None:
    """Run the dataset-specific timepoint-domain analysis.

    Each (run, atlas) combination is independent, so they run in parallel
    processes; ``max_workers`` defaults to one per available core.
    """
    subjects = hcp_data.find_subjects()
    if len(subjects) != 177:
        raise RuntimeError(f"Expected 177 complete participants, found {len(subjects)}")
    print(f"Timepoint-domain analysis for {len(subjects)} participants.", flush=True)

    jobs = [
        (run_label, atlas, hcp_data.atlas_label(atlas))
        for atlas in hcp_data.ATLASES
        for run_label in hcp_data.RUN_LABELS
    ]
    all_rows = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(analyse_timepoint_run_atlas, run_label, atlas, subjects): (run_label, label)
            for run_label, atlas, label in jobs
        }
        for future in as_completed(futures):
            run_label, label = futures[future]
            all_rows.extend(future.result())
            print(f"  done: timepoint {run_label} {label}", flush=True)

    pd.DataFrame(all_rows).to_csv(RESULTS_ROOT / "timepoint_dataset_summary.csv", index=False)
    print("Timepoint-domain analysis complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "domain", choices=("region", "timepoint", "all"), nargs="?", default="all"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Parallel worker processes (default: one per available core).",
    )
    arguments = parser.parse_args()
    if arguments.domain in ("region", "all"):
        run_region(max_workers=arguments.workers)
    if arguments.domain in ("timepoint", "all"):
        run_timepoint(max_workers=arguments.workers)


if __name__ == "__main__":
    main()
