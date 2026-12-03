"""
Order parameter of the example participant, for every run (Appendix C).

Uses the example participant 159239, the same as in the vMLE examples, and all four
resting-state runs (R1-R4) and all four movie-watching runs (M1-M4).

For each run, the regional phases at every timepoint are reduced to one complex number
z(t) = R(t) exp(i psi(t)): R(t) is the Kuramoto order parameter (how synchronised the
regions are) and psi(t) their circular mean phase. trajectory_summary() describes this
trajectory as an oscillator:

- mean_radius, std_radius, radius_cv: typical synchrony, its variability, and their ratio.
- mean_frequency_hz, std_frequency_hz, frequency_cv: typical rotation rate of the mean
  phase (signed: the sign gives the dominant rotation direction), its variability, and
  their ratio.
- direction_fraction: the fraction of timepoints rotating in the more common direction,
  in [0.5, 1]; 1 means the rotation direction never reverses.

Writes results/single_<run>_Schaefer400_trajectory.npy (read by figure_example.py) and
results/single_subject_summary.csv, and prints the summary.

Usage
-----
    python compute_example.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.hcp_data import ATLASES, atlas_label, find_runs, find_subjects, load
from analysis.order_parameter import mean_phase_reduction
from analysis.preprocessing import (
    analytic_signal,
    bandpass,
    central_crop,
    demean,
    zscore,
)
from analysis.trajectory import trajectory_summary

RUNS = ["R1", "R2", "R3", "R4", "M1", "M2", "M3", "M4"]

DT = 1.0  # 7T fMRI TR, in seconds
LOW, HIGH, ORDER = 0.027, 0.073, 4
ANALYSIS_TIMEPOINTS = 800
SUBJECT = "159239"

RESULTS_DIR = Path(__file__).with_name("results")


# ============================================================================
# Pipeline
# ============================================================================
def prepare_phase(data: np.ndarray) -> np.ndarray:
    """Return the instantaneous phase of a narrowband, z-scored signal."""
    raw = demean(data)
    filtered = bandpass(raw, DT, LOW, HIGH, ORDER, passback=True)
    scaled = zscore(filtered)
    _, phase = analytic_signal(scaled)
    return central_crop(phase, ANALYSIS_TIMEPOINTS)


def characterize(phase: np.ndarray) -> dict:
    """Return the summary quantities of an order parameter trajectory."""
    order, mean_phase = mean_phase_reduction(phase)
    trajectory = order * np.exp(1j * mean_phase)
    summary = trajectory_summary(trajectory, DT)
    summary["order"] = order
    summary["mean_phase"] = mean_phase
    return summary


# ============================================================================
# Entry point
# ============================================================================
def main() -> None:
    subjects = find_subjects()
    if SUBJECT not in subjects:
        raise RuntimeError(f"Subject {SUBJECT} not found among {len(subjects)} eligible subjects.")
    subject = SUBJECT
    print(f"{len(subjects)} eligible subjects; using fixed subject {subject}.")

    RESULTS_DIR.mkdir(exist_ok=True)
    runs_by_label = dict(find_runs(subject))

    summary_rows = []
    for run_label in RUNS:
        condition = "rest" if run_label.startswith("R") else "movie"
        path = runs_by_label[run_label]
        for atlas in ATLASES:
            label = atlas_label(atlas)
            data = load(path, atlas)
            phase = prepare_phase(data)
            result = characterize(phase)

            trajectory = result["order"] * np.exp(1j * result["mean_phase"])
            np.save(
                RESULTS_DIR / f"single_{run_label}_{label}_trajectory.npy",
                trajectory,
            )

            summary_rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "run": run_label,
                    "atlas_label": label,
                    "n_regions": phase.shape[1],
                    "n_timepoints": phase.shape[0],
                    "mean_radius": result["mean_radius"],
                    "std_radius": result["std_radius"],
                    "radius_cv": result["radius_cv"],
                    "mean_frequency_hz": result["mean_frequency_hz"],
                    "std_frequency_hz": result["std_frequency_hz"],
                    "frequency_cv": result["frequency_cv"],
                    "direction_fraction": result["direction_fraction"],
                }
            )
            print(f"  done: {run_label} {label}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "single_subject_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
