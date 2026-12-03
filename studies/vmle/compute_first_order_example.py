"""First-order vMLE and the order parameter for participant 159239, all eight runs.

For each run, the bandwidth is selected from the participant's file in the full cohort
sweep (results/cohort_sweep_full/) by the target-order rule: the smallest kappa in the
first contiguous interval of at least two grid points whose supported order is at least
one. Only the first vMLE mode is kept. The order parameter and the mode are summarised
separately (radius, frequency, direction fraction), and their coupling is measured by
radius correlation and 1:1 phase-locking in 60-TR sliding windows with a one-TR step.

Writes selections.csv, coordinate_metrics.csv, run_comparison.csv,
sliding_window_coupling.csv, trajectories.npz, the condition summaries and manifest.json
to results/first_order_example/, read by figure_first_order_example.py.

Usage
-----
    python compute_first_order_example.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis.coupling import sliding_window_correlation, sliding_window_phase_locking
from analysis.hcp_data import RUN_LABELS, find_runs, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.order_parameter import mean_phase_reduction
from analysis.paths import REPO
from analysis.trajectory import trajectory_summary
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


SUBJECT = "159239"
ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects" / f"{SUBJECT}.h5"
OUTPUT = HERE / "results" / "first_order_example"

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


def _summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_sd": float(np.std(values)),
        f"{prefix}_minimum": float(np.min(values)),
        f"{prefix}_q25": float(np.quantile(values, 0.25)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_q75": float(np.quantile(values, 0.75)),
        f"{prefix}_maximum": float(np.max(values)),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run_paths = dict(find_runs(SUBJECT))
    if list(run_paths) != list(RUN_LABELS):
        raise RuntimeError(f"Expected all eight runs for {SUBJECT}, found {list(run_paths)}")

    selection_rows: list[dict] = []
    metric_rows: list[dict] = []
    comparison_rows: list[dict] = []
    window_rows: list[dict] = []
    saved_trajectories: dict[str, np.ndarray] = {}

    with h5py.File(SWEEP, "r") as archive:
        for run in RUN_LABELS:
            scan = _scan(archive[run])
            selection = select_target_order(
                scan,
                target_order=TARGET_ORDER,
                min_grid_points=MIN_INTERVAL_GRID_POINTS,
            )
            if selection is None:
                raise RuntimeError(f"No stable first-order interval for {SUBJECT} {run}")
            selected_index = int(
                np.flatnonzero(np.isclose(scan.kappas, selection.kappa))[0]
            )
            if scan.order[selected_index] < TARGET_ORDER:
                raise RuntimeError(f"Selected unsupported kappa for {SUBJECT} {run}")

            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(f"Unexpected phase shape {phases.shape} for {run}")

            order_parameter = _complex_order_parameter(phases)
            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=1)
            mode = complex_modes(embedding)[:, 0]
            radial, locking = _sliding_relationship(order_parameter, mode)
            order_parameter_metrics = trajectory_summary(order_parameter, DT_SECONDS)
            mode_metrics = trajectory_summary(mode, DT_SECONDS)
            condition = "rest" if run.startswith("R") else "movie"

            selection_rows.append(
                {
                    "subject": SUBJECT,
                    "run": run,
                    "condition": condition,
                    "target_order": TARGET_ORDER,
                    "selected_kappa": selection.kappa,
                    "resolved_order_at_selected_kappa": int(scan.order[selected_index]),
                    "interval_start": selection.interval_start,
                    "interval_end": selection.interval_end,
                    "interval_grid_points": selection.grid_points,
                    "maximum_resolved_order": int(scan.order.max()),
                    "mode_1_eigenvalue_1": float(eigenvalues[0]),
                    "mode_1_eigenvalue_2": float(eigenvalues[1]),
                }
            )
            for coordinate, metrics in (("order parameter", order_parameter_metrics), ("vMLE_first_order", mode_metrics)):
                metric_rows.append(
                    {
                        "subject": SUBJECT,
                        "run": run,
                        "condition": condition,
                        "selected_kappa": selection.kappa,
                        "coordinate": coordinate,
                        **metrics,
                    }
                )

            comparison_rows.append(
                {
                    "subject": SUBJECT,
                    "run": run,
                    "condition": condition,
                    "selected_kappa": selection.kappa,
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
                    **_summary(radial, "radius_correlation"),
                    **_summary(locking, "phase_locking_1_1"),
                    "n_windows": len(radial),
                }
            )
            starts = np.arange(0, ANALYSIS_TIMEPOINTS - WINDOW_TR + 1, STEP_TR)
            for window_index, start in enumerate(starts):
                window_rows.append(
                    {
                        "subject": SUBJECT,
                        "run": run,
                        "condition": condition,
                        "selected_kappa": selection.kappa,
                        "window_index": window_index,
                        "window_start_tr": int(start),
                        "window_end_tr": int(start + WINDOW_TR - 1),
                        "window_centre_seconds": float(
                            (start + (WINDOW_TR - 1) / 2) * DT_SECONDS
                        ),
                        "radius_correlation": float(radial[window_index]),
                        "phase_locking_1_1": float(locking[window_index]),
                    }
                )

            saved_trajectories[f"{run}_order_parameter"] = order_parameter
            saved_trajectories[f"{run}_vmle_first_order"] = mode
            print(
                f"{run}: kappa={selection.kappa:.2f}, stable interval "
                f"[{selection.interval_start:.2f}, {selection.interval_end:.2f}], "
                f"order={scan.order[selected_index]}, "
                f"radius r={np.mean(radial):.3f}, PLV={np.mean(locking):.3f}",
                flush=True,
            )

    selections = pd.DataFrame(selection_rows)
    metrics = pd.DataFrame(metric_rows)
    comparisons = pd.DataFrame(comparison_rows)
    windows = pd.DataFrame(window_rows)
    selections.to_csv(OUTPUT / "selections.csv", index=False)
    metrics.to_csv(OUTPUT / "coordinate_metrics.csv", index=False)
    comparisons.to_csv(OUTPUT / "run_comparison.csv", index=False)
    windows.to_csv(OUTPUT / "sliding_window_coupling.csv", index=False)
    np.savez_compressed(OUTPUT / "trajectories.npz", **saved_trajectories)

    metric_columns = [
        column
        for column in metrics.select_dtypes(include=[np.number]).columns
        if column != "selected_kappa"
    ]
    metrics.groupby(["condition", "coordinate"])[metric_columns].agg(
        ["mean", "std"]
    ).to_csv(OUTPUT / "condition_coordinate_summary.csv")
    comparison_columns = [
        column
        for column in comparisons.select_dtypes(include=[np.number]).columns
        if column not in {"selected_kappa", "n_windows"}
    ]
    comparisons.groupby("condition")[comparison_columns].agg(["mean", "std"]).to_csv(
        OUTPUT / "condition_comparison_summary.csv"
    )

    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "analysis": "representative-participant first-order vMLE bridge to order parameter",
                "subject": SUBJECT,
                "runs": list(RUN_LABELS),
                "atlas": ATLAS,
                "analysis_timepoints": ANALYSIS_TIMEPOINTS,
                "target_order": TARGET_ORDER,
                "kappa_source": str(SWEEP.relative_to(REPO)),
                "selection_rule": (
                    "smallest kappa in the first contiguous interval of at least "
                    f"{MIN_INTERVAL_GRID_POINTS} grid points with consecutive "
                    f"supported order >= {TARGET_ORDER}"
                ),
                "mode_null_confidence": 0.95,
                "mode_nulls": ["random_phase", "dataset_specific_time_shift"],
                "window_tr": WINDOW_TR,
                "step_tr": STEP_TR,
                "dt_seconds": DT_SECONDS,
                "sliding_metrics": ["radius Pearson correlation", "1:1 phase locking"],
                "mean_radius_comparability": (
                    "reported descriptively within each coordinate only; absolute order parameter "
                    "and vMLE radii are not compared because their scales differ"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved analysis to {OUTPUT.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()
