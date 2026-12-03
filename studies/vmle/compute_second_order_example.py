"""Second-order vMLE trajectories for participant 159239, all eight runs.

For each run, the bandwidth is selected from the participant's file in the full cohort
sweep (results/cohort_sweep_full/) by the target-order rule: the smallest kappa in the
first contiguous interval of at least two grid points whose supported order is at least
two. Both retained modes are summarised separately (radius, frequency, direction fraction).

Writes selections.csv, coordinate_metrics.csv, trajectories.npz and manifest.json to
results/second_order_example/, read by figure_second_order_example.py.

Usage
-----
    python compute_second_order_example.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis.hcp_data import RUN_LABELS, find_runs, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, prepare_phase
from analysis.paths import REPO
from analysis.trajectory import trajectory_summary
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


SUBJECT = "159239"
ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects" / f"{SUBJECT}.h5"
OUTPUT = HERE / "results" / "second_order_example"

TARGET_ORDER = 2
MIN_INTERVAL_GRID_POINTS = 2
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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run_paths = dict(find_runs(SUBJECT))
    if list(run_paths) != list(RUN_LABELS):
        raise RuntimeError(f"Expected all eight runs for {SUBJECT}, found {list(run_paths)}")

    selection_rows: list[dict] = []
    metric_rows: list[dict] = []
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
                raise RuntimeError(f"No stable second-order interval for {SUBJECT} {run}")
            selected_index = int(
                np.flatnonzero(np.isclose(scan.kappas, selection.kappa))[0]
            )
            if scan.order[selected_index] < TARGET_ORDER:
                raise RuntimeError(f"Selected unsupported kappa for {SUBJECT} {run}")

            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(f"Unexpected phase shape {phases.shape} for {run}")

            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=2)
            modes = complex_modes(embedding)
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
                }
            )
            run_metrics = {}
            for mode_number in (1, 2):
                mode = modes[:, mode_number - 1]
                mode_metrics = trajectory_summary(mode, DT_SECONDS)
                metric_rows.append(
                    {
                        "subject": SUBJECT,
                        "run": run,
                        "condition": condition,
                        "selected_kappa": selection.kappa,
                        "mode": mode_number,
                        **mode_metrics,
                    }
                )
                saved_trajectories[f"{run}_mode{mode_number}"] = mode
                run_metrics[mode_number] = mode_metrics

            print(
                f"{run}: kappa={selection.kappa:.2f}, order={scan.order[selected_index]}, "
                f"d1={run_metrics[1]['direction_fraction']:.2f}, "
                f"d2={run_metrics[2]['direction_fraction']:.2f}",
                flush=True,
            )

    selections = pd.DataFrame(selection_rows)
    metrics = pd.DataFrame(metric_rows)
    selections.to_csv(OUTPUT / "selections.csv", index=False)
    metrics.to_csv(OUTPUT / "coordinate_metrics.csv", index=False)
    np.savez_compressed(OUTPUT / "trajectories.npz", **saved_trajectories)

    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "analysis": "representative-participant second-order vMLE trajectories",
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
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved analysis to {OUTPUT.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()
