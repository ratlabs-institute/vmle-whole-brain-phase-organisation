"""Power spectrum of the recordings, rest and movie, with the analysis passband.

Paper figure: preprocessing_validation_spectrum.pdf (Appendix A).

Reads results/spectra_cache.npz, written by compute_validation.py: for every participant
and run, the region-averaged power spectrum of the demeaned, unfiltered recording. Each
spectrum is normalised to sum to one before averaging, so the shaded band shows the spread
between participants rather than differences in overall power. Each condition pools its
four runs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.hcp_data import CONDITIONS
from analysis.narrowband import HIGH, LOW
from analysis.paths import publish_figure
from analysis.viz.style import (
    CONDITION_COLORS,
    FULL_WIDTH_MM,
    STYLE,
    figure_size,
    save_figure,
)

RESULTS = Path(__file__).with_name("results")
CONDITION_LABELS = {"rest": "Rest", "movie": "Movie"}


def plot(spectra: dict[str, np.ndarray], frequencies: np.ndarray) -> Path:
    """Mean ± s.d. normalised power spectrum of each condition, over the passband."""
    with plt.rc_context(STYLE):
        figure, axis = plt.subplots(figsize=figure_size(FULL_WIDTH_MM, 50), constrained_layout=True)
        axis.axvspan(LOW, HIGH, color="0.9", zorder=0, lw=0, label="passband")
        for condition, runs in CONDITIONS.items():
            pooled = np.concatenate([spectra[run] / spectra[run].sum(axis=1, keepdims=True) for run in runs])
            mean, sd = pooled.mean(axis=0), pooled.std(axis=0)
            colour = CONDITION_COLORS[condition]
            axis.plot(frequencies, mean, color=colour, lw=1.0, label=CONDITION_LABELS[condition])
            axis.fill_between(frequencies, mean - sd, mean + sd, color=colour, alpha=0.2, lw=0)

        axis.set_xlim(0, 0.15)
        axis.set_xlabel("frequency (Hz)")
        axis.set_ylabel("power (fraction of total)")
        figure.legend(loc="outside upper center", ncol=3, handlelength=1.2, frameon=False)

        output = RESULTS / "validation_spectrum.pdf"
        save_figure(figure, output)
        plt.close(figure)
    print(f"Saved {output}")
    return output


def main() -> None:
    with np.load(RESULTS / "spectra_cache.npz") as cache:
        frequencies = cache["frequencies"]
        spectra = {run: cache[run] for runs in CONDITIONS.values() for run in runs}
    publish_figure(plot(spectra, frequencies), "preprocessing_validation_spectrum.pdf")


if __name__ == "__main__":
    main()
