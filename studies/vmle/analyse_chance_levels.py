"""Cohort-wide chance levels for the two coupling measures, per mode.

Chance is estimated by pairing trajectories from different runs of the same participant:
each vMLE mode of one run is coupled with the global and network Kuramoto order parameters
of each of that participant's other runs. This keeps each trajectory's own dynamics
(frequency, smoothness, radius fluctuations) but removes any genuine relationship between
them. Chance is estimated separately for the first-order mode (at the run's kappa_1) and for
each of the two second-order modes (at the run's kappa_2), with the bandwidths selected as in
compute_first_order_cohort.py and compute_second_order_coupling.py, and also for the
coupling between the two second-order modes, by pairing mode 1 of one run with mode 2 of
another. Coupling uses the same sliding-window radius correlation and phase-locking value
(60-TR window, 1-TR step) as the real analyses.

Outputs
-------
results/chance_levels/subjects/        one checkpoint CSV per participant, reused if present
results/chance_levels/pairs.csv        one row per (subject, order, mode, run pair, target)
results/chance_levels/summary.csv      mean, s.d. and percentiles per order, mode and target,
                                       and over all targets, also printed
results/chance_levels/mode_pairs.csv   the mode-1-with-mode-2 pairings across runs, and their
                                       summary in mode_pair_summary.csv

Usage
-----
    python analyse_chance_levels.py [--workers 4]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis.coupling import sliding_window_correlation, sliding_window_phase_locking
from analysis.hcp_data import RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import prepare_phase
from analysis.vmle import complex_modes, vmle
from analysis.vmle_selection import select_target_order

import compute_second_order_coupling as oc  # its sweep archive, atlas and helpers

HERE = Path(__file__).parent

OUTPUT = HERE / "results" / "chance_levels"
CHECKPOINTS = OUTPUT / "subjects"
ORDERS = (1, 2)  # target orders: the first-order mode, and the two second-order modes
MIN_INTERVAL_GRID_POINTS = 2
WINDOW_TR = 60
STEP_TR = 1
MEASURES = ("radius_correlation_mean", "phase_locking_mean")


def _run_trajectories(subject: str, networks: list[str]) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Per target order and run: the modes of that order, and the stacked global + network
    order parameters."""
    run_paths = dict(find_runs(subject))
    masks = oc._network_masks(subject)
    out = {order: {} for order in ORDERS}
    with h5py.File(oc.SWEEP / f"{subject}.h5", "r") as archive:
        for run in RUN_LABELS:
            scan = oc._scan(archive[run])
            phases = None
            for order in ORDERS:
                selection = select_target_order(scan, target_order=order, min_grid_points=MIN_INTERVAL_GRID_POINTS)
                if selection is None:
                    continue
                if phases is None:
                    phases = prepare_phase(load(run_paths[run], oc.ATLAS))
                    unit = np.exp(1j * phases)
                    targets = np.column_stack(
                        [oc._complex_order_parameter(phases)] + [unit[:, masks[n]].mean(axis=1) for n in networks]
                    )
                _, embedding = vmle(phases, selection.kappa, n_modes=order)
                out[order][run] = (complex_modes(embedding), targets)
    return out


def _coupling(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean sliding-window radius correlation and phase-locking of trajectory a with each
    column of b."""
    combined = np.column_stack([a, b])
    radial = sliding_window_correlation(np.abs(combined), WINDOW_TR, STEP_TR)[:, 0, 1:]
    locking = sliding_window_phase_locking(np.angle(combined), WINDOW_TR, STEP_TR)[:, 0, 1:]
    return radial.mean(axis=0), locking.mean(axis=0)


def _analyse_subject(subject: str, networks: list[str]) -> list[dict]:
    trajectories = _run_trajectories(subject, networks)
    names = ["Global"] + networks
    rows = []
    for order, runs in trajectories.items():
        for run_a, (modes, _) in runs.items():
            for run_b, (other_modes, targets) in runs.items():
                if run_a == run_b:
                    continue
                for mode in range(1, order + 1):
                    radial, locking = _coupling(modes[:, mode - 1], targets)
                    for index, name in enumerate(names):
                        rows.append({
                            "subject": subject, "order": order, "mode": mode, "mode_run": run_a,
                            "target_run": run_b, "target": name,
                            "radius_correlation_mean": float(radial[index]),
                            "phase_locking_mean": float(locking[index]),
                        })
                if order == 2:  # mode 1 of one run with mode 2 of another
                    radial, locking = _coupling(modes[:, 0], other_modes[:, 1:2])
                    rows.append({
                        "subject": subject, "order": order, "mode": 0, "mode_run": run_a,
                        "target_run": run_b, "target": "Mode 2",
                        "radius_correlation_mean": float(radial[0]),
                        "phase_locking_mean": float(locking[0]),
                    })
    return rows


def _checkpointed(subject: str, networks: list[str]) -> str:
    path = CHECKPOINTS / f"{subject}.csv"
    if not path.exists() or "order" not in pd.read_csv(path, nrows=0).columns:
        pd.DataFrame(_analyse_subject(subject, networks)).to_csv(path, index=False)
    return subject


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    subjects = find_subjects()
    networks = sorted(set(oc._network_masks(subjects[0])))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_checkpointed, s, networks) for s in subjects]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 10 == 0 or done == len(subjects):
                print(f"{done}/{len(subjects)} subjects", flush=True)

    every = pd.concat([pd.read_csv(CHECKPOINTS / f"{s}.csv", dtype={"subject": str}) for s in subjects])
    pairs = every[every["mode"] > 0]
    mode_pairs = every[every["mode"] == 0].drop(columns=["mode", "target"])
    pairs.to_csv(OUTPUT / "pairs.csv", index=False)
    mode_pairs.to_csv(OUTPUT / "mode_pairs.csv", index=False)

    def _summarise(frame: pd.DataFrame) -> pd.Series:
        out = {}
        for measure in MEASURES:
            values = frame[measure]
            out[f"{measure}_mean"] = values.mean()
            out[f"{measure}_sd"] = values.std()
            out[f"{measure}_p05"] = values.quantile(0.05)
            out[f"{measure}_p95"] = values.quantile(0.95)
        out["n_pairs"] = len(frame)
        return pd.Series(out)

    summary = pairs.groupby(["order", "mode", "target"]).apply(_summarise)
    overall = pairs.groupby(["order", "mode"]).apply(_summarise)
    overall.index = pd.MultiIndex.from_tuples([(o, m, "All targets") for o, m in overall.index], names=summary.index.names)
    summary = pd.concat([summary, overall]).sort_index()
    summary.to_csv(OUTPUT / "summary.csv")
    print(summary.round(3).to_string())

    mode_pair_summary = mode_pairs.groupby("order").apply(_summarise)
    mode_pair_summary.to_csv(OUTPUT / "mode_pair_summary.csv")
    print("\nMode 1 with mode 2 of another run (second order):")
    print(mode_pair_summary.round(3).to_string())


if __name__ == "__main__":
    main()
