"""Coupling of the second-order vMLE modes: with each other, with the global order
parameter and with each of the 8 networks.

Uses the bandwidth selection of compute_second_order_cohort.py (1,412 of 1,416 datasets
qualify). For each dataset, the 11 series (mode 1, mode 2, the global order parameter and
the 8 networks' order parameters) are coupled pairwise in one pass: radius correlation and
phase-locking in 60-TR sliding windows with a one-TR step.

Writes mode_pair_dataset.csv, mode_order_parameter_dataset.csv, mode_network_dataset.csv
and manifest.json to results/second_order_coupling/. Work is checkpointed once per
participant; re-running skips completed participants; --force recomputes participants
that already pass validation.

Usage
-----
    python compute_second_order_coupling.py [--workers N] [--limit N] [--force]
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
from analysis.networks import full_brain_groups, region_names
from analysis.order_parameter import mean_phase_reduction
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects"
OUTPUT = HERE / "results" / "second_order_coupling"
CHECKPOINTS = OUTPUT / "subjects"

TARGET_ORDER = 2
MIN_INTERVAL_GRID_POINTS = 2
WINDOW_TR = 60
STEP_TR = 1


def _scan(group: h5py.Group) -> ModeScan:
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


def _network_masks(subject: str) -> dict[str, np.ndarray]:
    names = region_names(ATLAS, [subject])
    labels = full_brain_groups(names, "low")
    return {network: labels == network for network in sorted(set(labels))}


def _analyse_subject(subject: str, networks: list[str]) -> dict[str, list[dict]]:
    run_paths = dict(find_runs(subject))
    if list(run_paths) != list(RUN_LABELS):
        raise RuntimeError(f"Expected all eight runs for {subject}, found {list(run_paths)}")
    sweep_path = SWEEP / f"{subject}.h5"
    if not sweep_path.exists():
        raise RuntimeError(f"Missing completed sweep archive {sweep_path}")

    network_masks = _network_masks(subject)
    mode_pair_rows: list[dict] = []
    mode_order_parameter_rows: list[dict] = []
    mode_network_rows: list[dict] = []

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

            condition = "rest" if run.startswith("R") else "movie"
            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(f"Unexpected phase shape {phases.shape} for {subject} {run}")

            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=2)
            modes = complex_modes(embedding)  # (T, 2)
            order_parameter = _complex_order_parameter(phases)
            unit = np.exp(1j * phases)
            network_trajectories = np.column_stack(
                [unit[:, network_masks[network]].mean(axis=1) for network in networks]
            )

            # Column order: mode1, mode2, order parameter, network_0, ..., network_7
            combined = np.column_stack([modes[:, 0], modes[:, 1], order_parameter, network_trajectories])
            radii = np.abs(combined)
            angles = np.angle(combined)
            radial = sliding_window_correlation(radii, WINDOW_TR, STEP_TR)
            locking = sliding_window_phase_locking(angles, WINDOW_TR, STEP_TR)

            def _pair(i: int, j: int) -> tuple[float, float, float, float]:
                return (
                    float(radial[:, i, j].mean()),
                    float(radial[:, i, j].std()),
                    float(locking[:, i, j].mean()),
                    float(locking[:, i, j].std()),
                )

            base = {
                "subject": subject,
                "run": run,
                "condition": condition,
                "selected_kappa": float(selection.kappa),
            }

            r_mean, r_sd, p_mean, p_sd = _pair(0, 1)
            mode_pair_rows.append(
                {
                    **base,
                    "radius_correlation_mean": r_mean,
                    "radius_correlation_sd": r_sd,
                    "phase_locking_mean": p_mean,
                    "phase_locking_sd": p_sd,
                }
            )

            for mode_number, mode_index in ((1, 0), (2, 1)):
                r_mean, r_sd, p_mean, p_sd = _pair(mode_index, 2)
                mode_order_parameter_rows.append(
                    {
                        **base,
                        "mode": mode_number,
                        "radius_correlation_mean": r_mean,
                        "radius_correlation_sd": r_sd,
                        "phase_locking_mean": p_mean,
                        "phase_locking_sd": p_sd,
                    }
                )
                for network_index, network in enumerate(networks):
                    r_mean, r_sd, p_mean, p_sd = _pair(mode_index, 3 + network_index)
                    mode_network_rows.append(
                        {
                            **base,
                            "mode": mode_number,
                            "network": network,
                            "radius_correlation_mean": r_mean,
                            "radius_correlation_sd": r_sd,
                            "phase_locking_mean": p_mean,
                            "phase_locking_sd": p_sd,
                        }
                    )

    return {
        "mode_pair": mode_pair_rows,
        "mode_order_parameter": mode_order_parameter_rows,
        "mode_network": mode_network_rows,
    }


def _write_checkpoint(subject: str, records: dict[str, list[dict]]) -> None:
    for key, rows in records.items():
        destination = CHECKPOINTS / f"{subject}_{key}.csv"
        temporary = CHECKPOINTS / f"{subject}_{key}.tmp"
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(destination)


def _valid_checkpoint(subject: str) -> bool:
    paths = [CHECKPOINTS / f"{subject}_{key}.csv" for key in ("mode_pair", "mode_order_parameter", "mode_network")]
    if not all(path.exists() for path in paths):
        return False
    try:
        tables = [pd.read_csv(path) for path in paths]
    except Exception:
        return False
    if any(len(table) == 0 for table in tables):
        return False
    return all(
        table.select_dtypes(include=[np.number]).notna().all().all() for table in tables
    )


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

    networks = sorted(_network_masks(subjects[0]))

    if force:
        pending = subjects
    else:
        pending = [subject for subject in subjects if not _valid_checkpoint(subject)]
    completed_before = len(subjects) - len(pending)
    print(
        f"Second-order coupling (mode-mode, mode-order parameter, mode-network): {len(subjects)} participants, "
        f"{completed_before} checkpointed, {len(pending)} pending, {workers} workers.",
        flush=True,
    )

    started = time.perf_counter()
    if workers == 1:
        for number, subject in enumerate(pending, start=1):
            _write_checkpoint(subject, _analyse_subject(subject, networks))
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
                executor.submit(_analyse_subject, subject, networks): subject
                for subject in pending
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

    for key in ("mode_pair", "mode_order_parameter", "mode_network"):
        table = pd.concat(
            [pd.read_csv(CHECKPOINTS / f"{subject}_{key}.csv") for subject in subjects],
            ignore_index=True,
        )
        table.to_csv(OUTPUT / f"{key}_dataset.csv", index=False)
        print(f"  {key}: {len(table)} rows")

    manifest = {
        "analysis": "second-order vMLE coupling: mode-mode, mode-order parameter, mode-network",
        "participants": len(subjects),
        "complete_eligible_cohort": subjects == all_subjects,
        "runs": list(RUN_LABELS),
        "networks": networks,
        "atlas": ATLAS,
        "window_tr": WINDOW_TR,
        "step_tr": STEP_TR,
        "target_order": TARGET_ORDER,
        "min_interval_grid_points": MIN_INTERVAL_GRID_POINTS,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(subjects)} participants to {OUTPUT}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    main(arguments.workers, arguments.limit, arguments.force)
