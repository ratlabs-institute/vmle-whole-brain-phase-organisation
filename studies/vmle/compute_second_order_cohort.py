"""Second-order vMLE modes and the order parameter for every participant and run.

For each dataset, the bandwidth is selected from the full cohort sweep
(results/cohort_sweep_full/): the smallest kappa in the first contiguous interval of at
least two grid points whose supported order is at least two (the first-order rule with
target order 2). Datasets without such an interval are excluded (1,412 of 1,416 qualify).
Both modes and the global order parameter are summarised (radius, frequency, their
coefficients of variation, direction fraction).

Writes dataset_metrics.csv, run_mode_summary.csv, subject_condition_mode_metrics.csv and
manifest.json to results/second_order_cohort/. Work is checkpointed once per participant;
re-running skips completed participants and rebuilds the cohort tables from the
checkpoints; --force recomputes participants that already pass validation.

Usage
-----
    python compute_second_order_cohort.py [--workers N] [--limit N] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd

from analysis.hcp_data import RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.order_parameter import mean_phase_reduction
from analysis.trajectory import trajectory_summary
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects"
OUTPUT = HERE / "results" / "second_order_cohort"
CHECKPOINTS = OUTPUT / "subjects"

TARGET_ORDER = 2
MIN_INTERVAL_GRID_POINTS = 2
DT_SECONDS = 1.0

METRIC_NAMES = [
    "mean_radius",
    "std_radius",
    "radius_cv",
    "mean_frequency_hz",
    "std_frequency_hz",
    "frequency_cv",
    "dominant_frequency_hz",
    "direction_fraction",
]


def _scan(group: h5py.Group) -> ModeScan:
    """Reconstruct the canonical mode scan from one completed sweep group."""
    return ModeScan(
        kappas=group["kappas"][:],
        observed_ratios=group["observed_resolution_ratios"][:],
        observed_pair_eigenvalues=group["observed_pair_eigenvalues"][:],
        ratio_thresholds=group["random_resolution_thresholds"][:],
        eigenvalue_thresholds=group["shift_eigenvalue_thresholds"][:],
        pair_resolved=group["pair_resolved"][:].astype(bool),
        organised=group["organised"][:].astype(bool),
        supported=group["supported"][:].astype(bool),
        order=group["supported_order"][:].astype(int),
    )


def _complex_order_parameter(phases: np.ndarray) -> np.ndarray:
    radius, angle = mean_phase_reduction(phases)
    return radius * np.exp(1j * angle)


def _prefix(values: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _analyse_subject(subject: str) -> list[dict[str, float | int | str]]:
    """Return one record per (run, mode 1|2) for a participant's eligible runs."""
    run_paths = dict(find_runs(subject))
    if list(run_paths) != list(RUN_LABELS):
        raise RuntimeError(f"Expected all eight runs for {subject}, found {list(run_paths)}")
    sweep_path = SWEEP / f"{subject}.h5"
    if not sweep_path.exists():
        raise RuntimeError(f"Missing completed sweep archive {sweep_path}")

    records: list[dict[str, float | int | str]] = []
    with h5py.File(sweep_path, "r") as archive:
        for run in RUN_LABELS:
            if run not in archive or not bool(archive[run].attrs.get("complete", False)):
                raise RuntimeError(f"Incomplete sweep result for {subject} {run}")
            scan = _scan(archive[run])
            selection = select_target_order(
                scan, target_order=TARGET_ORDER, min_grid_points=MIN_INTERVAL_GRID_POINTS
            )
            if selection is None:
                continue
            selected_indices = np.flatnonzero(np.isclose(scan.kappas, selection.kappa))
            if selected_indices.size != 1:
                raise RuntimeError(f"Ambiguous selected kappa for {subject} {run}")
            selected_order = int(scan.order[int(selected_indices[0])])
            if selected_order < TARGET_ORDER:
                raise RuntimeError(f"Selected unsupported kappa for {subject} {run}")

            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(f"Unexpected phase shape {phases.shape} for {subject} {run}")

            order_parameter = _complex_order_parameter(phases)
            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=2)
            modes = complex_modes(embedding)
            order_parameter_metrics = trajectory_summary(order_parameter, DT_SECONDS)

            condition = "rest" if run.startswith("R") else "movie"
            for mode_number in (1, 2):
                mode_metrics = trajectory_summary(modes[:, mode_number - 1], DT_SECONDS)
                records.append(
                    {
                        "subject": subject,
                        "run": run,
                        "condition": condition,
                        "mode": mode_number,
                        "selected_kappa": float(selection.kappa),
                        "resolved_order_at_selected_kappa": selected_order,
                        "interval_start": float(selection.interval_start),
                        "interval_end": float(selection.interval_end),
                        "interval_grid_points": int(selection.grid_points),
                        "maximum_resolved_order": int(scan.order.max()),
                        "eigenvalue": float(eigenvalues[2 * (mode_number - 1)]),
                        **_prefix(mode_metrics, "mode"),
                        **_prefix(order_parameter_metrics, "order_parameter"),
                    }
                )
    return records


def _write_checkpoint(subject: str, records: list[dict]) -> None:
    destination = CHECKPOINTS / f"{subject}.csv"
    temporary = CHECKPOINTS / f"{subject}.tmp"
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(destination)


def _valid_checkpoint(subject: str) -> bool:
    path = CHECKPOINTS / f"{subject}.csv"
    if not path.exists():
        return False
    try:
        table = pd.read_csv(path)
    except Exception:
        return False
    if len(table) == 0 or len(table) % 2 != 0:
        return False
    return (
        table["subject"].astype(str).eq(subject).all()
        and table["resolved_order_at_selected_kappa"].ge(TARGET_ORDER).all()
        and table.select_dtypes(include=[np.number]).notna().all().all()
    )


def _write_cohort_outputs(subjects: list[str]) -> None:
    dataset = pd.concat(
        [pd.read_csv(CHECKPOINTS / f"{subject}.csv") for subject in subjects],
        ignore_index=True,
    )
    if dataset.duplicated(["subject", "run", "mode"]).any():
        raise RuntimeError("Duplicate subject-run-mode records in cohort output")
    numeric = dataset.select_dtypes(include=[np.number])
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("Non-finite values in cohort output")

    dataset.to_csv(OUTPUT / "dataset_metrics.csv", index=False)

    mode_metric_columns = [f"mode_{metric}" for metric in METRIC_NAMES]
    run_summary = dataset.groupby(["run", "condition", "mode"])[mode_metric_columns].agg(
        ["mean", "std", "median", "count"]
    )
    run_summary.to_csv(OUTPUT / "run_mode_summary.csv")

    subject_condition = dataset.groupby(
        ["subject", "condition", "mode"], as_index=False
    )[mode_metric_columns].mean()
    subject_condition.to_csv(OUTPUT / "subject_condition_mode_metrics.csv", index=False)


def main(workers: int, limit: int | None, force: bool) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    all_subjects = find_subjects()
    subjects = all_subjects if limit is None else all_subjects[:limit]
    if not subjects:
        raise RuntimeError("No eligible participants found")
    missing_sweeps = [subject for subject in subjects if not (SWEEP / f"{subject}.h5").exists()]
    if missing_sweeps:
        raise RuntimeError(f"Missing sweep archives for {missing_sweeps[:5]}")

    if force:
        pending = subjects
    else:
        pending = [subject for subject in subjects if not _valid_checkpoint(subject)]
    completed_before = len(subjects) - len(pending)
    print(
        f"Second-order cohort characterisation: {len(subjects)} participants, "
        f"{completed_before} checkpointed, {len(pending)} pending, {workers} workers.",
        flush=True,
    )

    started = time.perf_counter()
    if workers == 1:
        for number, subject in enumerate(pending, start=1):
            _write_checkpoint(subject, _analyse_subject(subject))
            elapsed = time.perf_counter() - started
            rate = number / elapsed
            remaining = (len(pending) - number) / rate if rate else float("nan")
            print(
                f"[{number}/{len(pending)}] {subject} complete; "
                f"elapsed {elapsed / 60:.1f} min; ETA {remaining / 60:.1f} min",
                flush=True,
            )
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_analyse_subject, subject): subject for subject in pending
            }
            for number, future in enumerate(as_completed(futures), start=1):
                subject = futures[future]
                _write_checkpoint(subject, future.result())
                elapsed = time.perf_counter() - started
                rate = number / elapsed
                remaining = (len(pending) - number) / rate if rate else float("nan")
                print(
                    f"[{number}/{len(pending)}] {subject} complete; "
                    f"elapsed {elapsed / 60:.1f} min; ETA {remaining / 60:.1f} min",
                    flush=True,
                )

    invalid = [subject for subject in subjects if not _valid_checkpoint(subject)]
    if invalid:
        raise RuntimeError(f"Invalid participant checkpoints: {invalid[:5]}")
    _write_cohort_outputs(subjects)

    dataset = pd.concat(
        [pd.read_csv(CHECKPOINTS / f"{subject}.csv") for subject in subjects],
        ignore_index=True,
    )
    n_eligible_datasets = len(dataset) // 2
    manifest = {
        "analysis": "second-order vMLE mode characterisation with whole-brain order parameter",
        "participants": len(subjects),
        "total_datasets": len(subjects) * len(RUN_LABELS),
        "eligible_datasets": n_eligible_datasets,
        "complete_eligible_cohort": subjects == all_subjects,
        "runs": list(RUN_LABELS),
        "atlas": ATLAS,
        "target_order": TARGET_ORDER,
        "min_interval_grid_points": MIN_INTERVAL_GRID_POINTS,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Saved {len(subjects)} participants ({n_eligible_datasets} eligible "
        f"second-order datasets) to {OUTPUT}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    main(arguments.workers, arguments.limit, arguments.force)
