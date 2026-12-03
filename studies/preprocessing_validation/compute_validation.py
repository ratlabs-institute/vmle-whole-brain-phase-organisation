"""
Validation metrics of the narrowband phase extraction, for every participant and run (Appendix A).

Each run of the 177 participants with all four 7T rest and all four 7T movie runs is demeaned,
band-pass filtered (0.027-0.073 Hz, fourth-order Butterworth, forward and backward), z-scored
and Hilbert transformed, using the Schaefer 400 + Tian S3 atlas. Filtering and the Hilbert
transform use the complete recording; the metrics use the central 800 timepoints. For each
run, the metrics gamma, V1, V2 and V3 are averaged over regions.

Writes to results/:
    validation_table.csv          one row per participant and run
    validation_worst_cases.csv    the worst value of V1, V2 and V3 per run
    spectra_cache.npz             the region-averaged power spectrum of every run, for figure_spectrum.py

Prints the mean and s.d. of each metric per run and the worst values.
analyse_conditions.py and figure_variance.py read validation_table.csv.

Usage
-----
    python compute_validation.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.hcp_data import ATLAS, DT, RUN_LABELS, find_runs, find_subjects, load
from analysis.narrowband import ANALYSIS_TIMEPOINTS, HIGH, LOW
from analysis.narrowband import FILTER_ORDER as ORDER
from analysis.preprocessing import (
    analytic_signal,
    bandpass,
    central_crop,
    demean,
    low_amplitude_fraction,
    power_fraction,
    power_spectrum,
    zscore,
)

SEGMENT_LENGTH = 400
AMPLITUDE_THRESHOLD = 0.01
RESULTS_DIR = Path(__file__).with_name("results")


# ============================================================================
# Pipeline
# ============================================================================
def validate(data: np.ndarray) -> dict[str, np.ndarray]:
    """Return gamma, V1, V2, V3 for every region of one run."""
    raw = demean(data)
    filtered = bandpass(raw, DT, LOW, HIGH, ORDER, passback=True)
    scaled = zscore(filtered)
    amplitude, _ = analytic_signal(scaled)

    raw = central_crop(raw, ANALYSIS_TIMEPOINTS)
    filtered = central_crop(filtered, ANALYSIS_TIMEPOINTS)
    amplitude = central_crop(amplitude, ANALYSIS_TIMEPOINTS)

    return {
        "gamma": power_fraction(raw, DT, LOW, HIGH, SEGMENT_LENGTH),
        "V1": power_fraction(filtered, DT, LOW, HIGH, SEGMENT_LENGTH),
        "V2": power_fraction(amplitude, DT, 0.0, LOW, SEGMENT_LENGTH),
        "V3": low_amplitude_fraction(amplitude, AMPLITUDE_THRESHOLD),
    }


def spectrum(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the frequency axis and mean power spectrum across regions."""
    raw = central_crop(demean(data), ANALYSIS_TIMEPOINTS)
    frequencies, density = power_spectrum(raw, DT, SEGMENT_LENGTH)
    return frequencies, density.mean(axis=1)


# ============================================================================
# Entry point
# ============================================================================
def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    subjects = find_subjects()
    print(f"{len(subjects)} subjects with all eight runs.")

    rows = []
    spectra: dict[str, list[np.ndarray]] = {run: [] for run in RUN_LABELS}
    frequencies = None

    for subject in subjects:
        for run, path in find_runs(subject):
            data = load(path, ATLAS)
            metrics = validate(data)
            rows.append(
                {
                    "subject": subject,
                    "run": run,
                    **{name: values.mean() for name, values in metrics.items()},
                }
            )
            frequencies, mean_density = spectrum(data)
            spectra[run].append(mean_density)

    table = pd.DataFrame(rows)
    print(table.groupby("run")[["gamma", "V1", "V2", "V3"]].agg(["mean", "std"]))
    table.to_csv(RESULTS_DIR / "validation_table.csv", index=False)

    worst = (
        table.groupby("run", as_index=False)
        .agg(V1_min=("V1", "min"), V2_min=("V2", "min"), V3_max=("V3", "max"))
    )
    worst.to_csv(RESULTS_DIR / "validation_worst_cases.csv", index=False)
    print("\nWorst subject-level values:")
    print(worst.to_string(index=False))

    np.savez(
        RESULTS_DIR / "spectra_cache.npz",
        frequencies=frequencies,
        **{run: np.array(values) for run, values in spectra.items()},
    )
    print("Saved spectra_cache.npz; figure_spectrum.py draws the spectrum figure from it.")


if __name__ == "__main__":
    main()
