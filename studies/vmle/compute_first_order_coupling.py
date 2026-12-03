"""Coupling of the first-order vMLE mode with each of the 8 networks.

For every participant-run dataset, extracts the first-order mode as
compute_first_order_cohort.py does (same sweep, same selection rule) and reduces the
450-region phases to the order parameter of each of the 8 networks (the 7 Yeo cortical
networks plus one subcortex group; analysis.networks.full_brain_groups). Radius
correlation and phase-locking between the mode and each network's order parameter are
measured in 60-TR sliding windows with a one-TR step.

Writes dataset_network_coupling.csv, subject_condition_coupling.csv,
run_network_summary.csv and manifest.json to results/first_order_coupling/. Work is
checkpointed once per participant; re-running skips completed participants and rebuilds
the cohort tables from the checkpoints; --force recomputes participants that already pass
validation.

Usage
-----
    python compute_first_order_coupling.py [--workers N] [--limit N] [--force]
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
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import ModeScan, select_target_order

HERE = Path(__file__).parent


ATLAS = "Schaefer7Networks-Tian_400parcels-S3_dense-fsLR32k"
SWEEP = HERE / "results" / "cohort_sweep_full" / "subjects"
OUTPUT = HERE / "results" / "first_order_coupling"
CHECKPOINTS = OUTPUT / "subjects"

TARGET_ORDER = 1
MIN_INTERVAL_GRID_POINTS = 2
WINDOW_TR = 60
STEP_TR = 1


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


def _network_masks(subject: str) -> dict[str, np.ndarray]:
    names = region_names(ATLAS, [subject])
    labels = full_brain_groups(names, "low")
    return {network: labels == network for network in sorted(set(labels))}


def _analyse_subject(subject: str) -> list[dict[str, float | int | str]]:
    """Return one long record per (run, network) for a participant."""
    run_paths = dict(find_runs(subject))
    if list(run_paths) != list(RUN_LABELS):
        raise RuntimeError(f"Expected all eight runs for {subject}, found {list(run_paths)}")
    sweep_path = SWEEP / f"{subject}.h5"
    if not sweep_path.exists():
        raise RuntimeError(f"Missing completed sweep archive {sweep_path}")

    network_masks = _network_masks(subject)
    networks = list(network_masks)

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
                raise RuntimeError(f"No stable first-order interval for {subject} {run}")
            selected_indices = np.flatnonzero(np.isclose(scan.kappas, selection.kappa))
            if selected_indices.size != 1:
                raise RuntimeError(f"Ambiguous selected kappa for {subject} {run}")
            selected_order = int(scan.order[int(selected_indices[0])])
            if selected_order < TARGET_ORDER:
                raise RuntimeError(f"Selected unsupported kappa for {subject} {run}")

            phases = prepare_phase(load(run_paths[run], ATLAS))
            if phases.shape != (ANALYSIS_TIMEPOINTS, 450):
                raise RuntimeError(f"Unexpected phase shape {phases.shape} for {subject} {run}")

            eigenvalues, embedding = vmle(phases, selection.kappa, n_modes=1)
            mode = complex_modes(embedding)[:, 0]

            unit = np.exp(1j * phases)
            network_trajectories = np.column_stack(
                [unit[:, network_masks[network]].mean(axis=1) for network in networks]
            )
            combined = np.column_stack([mode, network_trajectories])
            radii = np.abs(combined)
            angles = np.angle(combined)
            radial = sliding_window_correlation(radii, WINDOW_TR, STEP_TR)[:, 0, 1:]
            locking = sliding_window_phase_locking(angles, WINDOW_TR, STEP_TR)[:, 0, 1:]

            for index, network in enumerate(networks):
                records.append(
                    {
                        "subject": subject,
                        "run": run,
                        "condition": "rest" if run.startswith("R") else "movie",
                        "network": network,
                        "selected_kappa": float(selection.kappa),
                        "n_regions": int(network_masks[network].sum()),
                        "radius_correlation_mean": float(radial[:, index].mean()),
                        "radius_correlation_sd": float(radial[:, index].std()),
                        "phase_locking_mean": float(locking[:, index].mean()),
                        "phase_locking_sd": float(locking[:, index].std()),
                        "n_windows": int(radial.shape[0]),
                    }
                )
    return records


def _write_checkpoint(subject: str, records: list[dict]) -> None:
    destination = CHECKPOINTS / f"{subject}.csv"
    temporary = CHECKPOINTS / f"{subject}.tmp"
    pd.DataFrame(records).to_csv(temporary, index=False)
    temporary.replace(destination)


def _valid_checkpoint(subject: str, n_networks: int) -> bool:
    path = CHECKPOINTS / f"{subject}.csv"
    if not path.exists():
        return False
    try:
        table = pd.read_csv(path)
    except Exception:
        return False
    return (
        len(table) == len(RUN_LABELS) * n_networks
        and table["subject"].astype(str).eq(subject).all()
        and table.select_dtypes(include=[np.number]).notna().all().all()
    )


def _write_cohort_outputs(subjects: list[str]) -> None:
    dataset = pd.concat(
        [pd.read_csv(CHECKPOINTS / f"{subject}.csv") for subject in subjects],
        ignore_index=True,
    )
    networks = sorted(dataset["network"].unique())
    expected_rows = len(subjects) * len(RUN_LABELS) * len(networks)
    if len(dataset) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, found {len(dataset)}")
    numeric = dataset.select_dtypes(include=[np.number])
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("Non-finite values in cohort output")

    dataset.to_csv(OUTPUT / "dataset_network_coupling.csv", index=False)

    subject_condition = dataset.groupby(
        ["subject", "condition", "network"], as_index=False
    )[["radius_correlation_mean", "phase_locking_mean"]].mean()
    subject_condition.to_csv(OUTPUT / "subject_condition_coupling.csv", index=False)

    run_summary = dataset.groupby(["run", "condition", "network"])[
        ["radius_correlation_mean", "phase_locking_mean"]
    ].agg(["mean", "std", "median", "count"])
    run_summary.to_csv(OUTPUT / "run_network_summary.csv")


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

    n_networks = len(_network_masks(subjects[0]))

    if force:
        pending = subjects
    else:
        pending = [subject for subject in subjects if not _valid_checkpoint(subject, n_networks)]
    completed_before = len(subjects) - len(pending)
    print(
        f"First-order vMLE mode vs {n_networks} whole-brain networks: {len(subjects)} participants, "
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

    invalid = [subject for subject in subjects if not _valid_checkpoint(subject, n_networks)]
    if invalid:
        raise RuntimeError(f"Invalid participant checkpoints: {invalid[:5]}")
    _write_cohort_outputs(subjects)
    manifest = {
        "analysis": "first-order vMLE mode vs whole-brain network coupling",
        "participants": len(subjects),
        "datasets": len(subjects) * len(RUN_LABELS),
        "complete_eligible_cohort": subjects == all_subjects,
        "runs": list(RUN_LABELS),
        "networks": sorted(_network_masks(subjects[0])),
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
