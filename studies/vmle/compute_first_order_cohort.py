"""First-order vMLE and the order parameter for every participant and run.

For each dataset, the bandwidth is selected from the full cohort sweep
(results/cohort_sweep_full/) by the rule used for the representative participant: the
smallest kappa in the first contiguous interval of at least two grid points whose supported
order is at least one. Only the first vMLE mode is kept. The order parameter and the mode
are summarised separately (radius, frequency, direction fraction), and their coupling is
measured by radius correlation and 1:1 phase-locking in 60-TR sliding windows with a
one-TR step.

Writes dataset_metrics.csv, coordinate_metrics.csv, selections.csv, run_comparison.csv,
per-participant-condition tables, run and condition summaries and manifest.json to
results/first_order_cohort/. Work is checkpointed once per participant; re-running skips
completed participants and rebuilds the cohort tables from the checkpoints.

Usage
-----
    python compute_first_order_cohort.py [--workers N] [--limit N] [--force]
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

from analysis.coupling import sliding_window_correlation, sliding_window_phase_locking
from analysis.hcp_data import RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.order_parameter import mean_phase_reduction
from analysis.paths import REPO
from analysis.trajectory import trajectory_summary
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects"
OUTPUT = HERE / "results" / "first_order_cohort"
CHECKPOINTS = OUTPUT / "subjects"

TARGET_ORDER = 1
MIN_INTERVAL_GRID_POINTS = 2
WINDOW_TR = 60
STEP_TR = 1
DT_SECONDS = 1.0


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


def _sliding_relationship(
    order_parameter: np.ndarray,
    mode: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    radii = np.column_stack((np.abs(order_parameter), np.abs(mode)))
    angles = np.column_stack((np.angle(order_parameter), np.angle(mode)))
    radial = sliding_window_correlation(radii, WINDOW_TR, STEP_TR)[:, 0, 1]
    locking = sliding_window_phase_locking(angles, WINDOW_TR, STEP_TR)[:, 0, 1]
    return radial, locking


def _distribution_summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_sd": float(np.std(values)),
        f"{prefix}_minimum": float(np.min(values)),
        f"{prefix}_q25": float(np.quantile(values, 0.25)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_q75": float(np.quantile(values, 0.75)),
        f"{prefix}_maximum": float(np.max(values)),
    }


def _prefix(values: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _analyse_subject(subject: str) -> list[dict[str, float | int | str]]:
    """Return one wide record for each of a participant's eight runs."""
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
                scan,
                target_order=TARGET_ORDER,
                min_grid_points=MIN_INTERVAL_GRID_POINTS,
            )
            if selection is None:
                raise RuntimeError(f"No stable first-order interval for {subject} {run}")
            selected_indices = np.flatnonzero(
                np.isclose(scan.kappas, selection.kappa)
            )
            if selected_indices.size != 1:
                raise RuntimeError(f"Ambiguous selected kappa for {subject} {run}")
            selected_index = int(selected_indices[0])
            selected_order = int(scan.order[selected_index])
            if selected_order < TARGET_ORDER:
                raise RuntimeError(f"Selected unsupported kappa for {subject} {run}")

            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(
                    f"Unexpected phase shape {phases.shape} for {subject} {run}"
                )

            order_parameter = _complex_order_parameter(phases)
            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=1)
            mode = complex_modes(embedding)[:, 0]
            radial, locking = _sliding_relationship(order_parameter, mode)
            order_parameter_metrics = trajectory_summary(order_parameter, DT_SECONDS)
            mode_metrics = trajectory_summary(mode, DT_SECONDS)

            records.append(
                {
                    "subject": subject,
                    "run": run,
                    "condition": "rest" if run.startswith("R") else "movie",
                    "selected_kappa": float(selection.kappa),
                    "resolved_order_at_selected_kappa": selected_order,
                    "interval_start": float(selection.interval_start),
                    "interval_end": float(selection.interval_end),
                    "interval_grid_points": int(selection.grid_points),
                    "maximum_resolved_order": int(scan.order.max()),
                    "mode_1_eigenvalue_1": float(eigenvalues[0]),
                    "mode_1_eigenvalue_2": float(eigenvalues[1]),
                    **_prefix(order_parameter_metrics, "order_parameter"),
                    **_prefix(mode_metrics, "vmle"),
                    "mean_frequency_difference_hz": abs(
                        mode_metrics["mean_frequency_hz"]
                        - order_parameter_metrics["mean_frequency_hz"]
                    ),
                    "dominant_frequency_difference_hz": abs(
                        mode_metrics["dominant_frequency_hz"]
                        - order_parameter_metrics["dominant_frequency_hz"]
                    ),
                    "radius_cv_difference": (
                        mode_metrics["radius_cv"] - order_parameter_metrics["radius_cv"]
                    ),
                    "frequency_cv_difference": (
                        mode_metrics["frequency_cv"] - order_parameter_metrics["frequency_cv"]
                    ),
                    "direction_fraction_difference": (
                        mode_metrics["direction_fraction"]
                        - order_parameter_metrics["direction_fraction"]
                    ),
                    **_distribution_summary(radial, "radius_correlation"),
                    **_distribution_summary(locking, "phase_locking_1_1"),
                    "n_windows": int(len(radial)),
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
    return (
        len(table) == len(RUN_LABELS)
        and table["subject"].astype(str).eq(subject).all()
        and table["run"].tolist() == list(RUN_LABELS)
        and table["resolved_order_at_selected_kappa"].ge(TARGET_ORDER).all()
        and table.select_dtypes(include=[np.number]).notna().all().all()
    )


def _long_coordinate_table(datasets: pd.DataFrame) -> pd.DataFrame:
    identity = ["subject", "run", "condition", "selected_kappa"]
    metric_names = [
        "mean_radius",
        "std_radius",
        "radius_cv",
        "mean_frequency_hz",
        "std_frequency_hz",
        "frequency_cv",
        "dominant_frequency_hz",
        "direction_fraction",
    ]
    tables = []
    for prefix, coordinate in (("order_parameter", "order parameter"), ("vmle", "vMLE_first_order")):
        columns = identity + [f"{prefix}_{metric}" for metric in metric_names]
        table = datasets[columns].copy()
        table.columns = identity + metric_names
        table.insert(4, "coordinate", coordinate)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _write_cohort_outputs(subjects: list[str]) -> None:
    datasets = pd.concat(
        [pd.read_csv(CHECKPOINTS / f"{subject}.csv") for subject in subjects],
        ignore_index=True,
    )
    expected_rows = len(subjects) * len(RUN_LABELS)
    if len(datasets) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} dataset rows, found {len(datasets)}")
    if datasets.duplicated(["subject", "run"]).any():
        raise RuntimeError("Duplicate subject-run records in cohort output")
    numeric = datasets.select_dtypes(include=[np.number])
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("Non-finite values in cohort output")

    datasets.to_csv(OUTPUT / "dataset_metrics.csv", index=False)
    coordinates = _long_coordinate_table(datasets)
    coordinates.to_csv(OUTPUT / "coordinate_metrics.csv", index=False)

    selection_columns = [
        "subject",
        "run",
        "condition",
        "selected_kappa",
        "resolved_order_at_selected_kappa",
        "interval_start",
        "interval_end",
        "interval_grid_points",
        "maximum_resolved_order",
        "mode_1_eigenvalue_1",
        "mode_1_eigenvalue_2",
    ]
    datasets[selection_columns].to_csv(OUTPUT / "selections.csv", index=False)
    comparison_columns = [
        column
        for column in datasets.columns
        if column.startswith(("radius_correlation_", "phase_locking_1_1_"))
    ]
    comparison_columns = [
        "subject",
        "run",
        "condition",
        "selected_kappa",
        "mean_frequency_difference_hz",
        "dominant_frequency_difference_hz",
        "radius_cv_difference",
        "frequency_cv_difference",
        "direction_fraction_difference",
        *comparison_columns,
        "n_windows",
    ]
    datasets[comparison_columns].to_csv(OUTPUT / "run_comparison.csv", index=False)

    coordinate_numeric = [
        column
        for column in coordinates.select_dtypes(include=[np.number]).columns
        if column != "selected_kappa"
    ]
    subject_condition_coordinates = (
        coordinates.groupby(["subject", "condition", "coordinate"], as_index=False)[
            coordinate_numeric
        ]
        .mean()
    )
    subject_condition_coordinates.to_csv(
        OUTPUT / "subject_condition_coordinate_metrics.csv", index=False
    )

    comparison_numeric = [
        column
        for column in datasets[comparison_columns].select_dtypes(include=[np.number]).columns
        if column not in {"selected_kappa", "n_windows"}
    ]
    subject_condition_comparisons = (
        datasets.groupby(["subject", "condition"], as_index=False)[comparison_numeric]
        .mean()
    )
    subject_condition_comparisons.to_csv(
        OUTPUT / "subject_condition_comparison.csv", index=False
    )

    run_coordinate_summary = (
        coordinates.groupby(["run", "condition", "coordinate"])[coordinate_numeric]
        .agg(["mean", "std", "median", "count"])
    )
    run_coordinate_summary.to_csv(OUTPUT / "run_coordinate_summary.csv")
    run_comparison_summary = (
        datasets.groupby(["run", "condition"])[comparison_numeric]
        .agg(["mean", "std", "median", "count"])
    )
    run_comparison_summary.to_csv(OUTPUT / "run_comparison_summary.csv")

    condition_coordinate_summary = (
        subject_condition_coordinates.groupby(["condition", "coordinate"])[
            coordinate_numeric
        ]
        .agg(["mean", "std", "median", "count"])
    )
    condition_coordinate_summary.to_csv(OUTPUT / "condition_coordinate_summary.csv")
    condition_comparison_summary = (
        subject_condition_comparisons.groupby("condition")[comparison_numeric]
        .agg(["mean", "std", "median", "count"])
    )
    condition_comparison_summary.to_csv(OUTPUT / "condition_comparison_summary.csv")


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
        f"First-order cohort comparison: {len(subjects)} participants, "
        f"{completed_before} checkpointed, {len(pending)} pending, "
        f"{workers} workers.",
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
    complete_cohort = subjects == all_subjects
    manifest = {
        "analysis": "cohort first-order vMLE bridge to order parameter",
        "participants": len(subjects),
        "datasets": len(subjects) * len(RUN_LABELS),
        "complete_eligible_cohort": complete_cohort,
        "runs": list(RUN_LABELS),
        "atlas": ATLAS,
        "analysis_timepoints": ANALYSIS_TIMEPOINTS,
        "target_order": TARGET_ORDER,
        "kappa_source": str(SWEEP.relative_to(REPO)),
        "selection_rule": (
            "smallest kappa in the first contiguous interval of at least "
            f"{MIN_INTERVAL_GRID_POINTS} grid points with consecutive supported "
            f"order >= {TARGET_ORDER}"
        ),
        "mode_null_confidence": 0.95,
        "mode_nulls": ["random_phase", "dataset_specific_time_shift"],
        "window_tr": WINDOW_TR,
        "step_tr": STEP_TR,
        "dt_seconds": DT_SECONDS,
        "sliding_metrics": ["radius Pearson correlation", "1:1 phase locking"],
        "aggregation": (
            "dataset metrics are retained for every run; subject-condition summaries "
            "are arithmetic means over the four runs"
        ),
        "mean_radius_comparability": (
            "reported descriptively within each coordinate only; absolute order parameter and "
            "vMLE radii are not compared because their scales differ"
        ),
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    elapsed = time.perf_counter() - started
    print(
        f"Saved {len(subjects) * len(RUN_LABELS)} dataset results to "
        f"{OUTPUT.relative_to(REPO)} in {elapsed / 60:.1f} min.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(10, (os.cpu_count() or 2) - 2)),
        help="parallel participant workers (default leaves two logical cores free)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="analyse only the first N eligible participants (for testing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recompute participant checkpoints that already pass validation",
    )
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("--workers must be at least 1")
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be at least 1")
    main(arguments.workers, arguments.limit, arguments.force)
