"""The narrowband activity and phase every analysis starts from.

Each run is demeaned, band-pass filtered to 0.027-0.073 Hz (fourth-order Butterworth,
forward and backward), z-scored, and turned into an analytic signal; the central 800
timepoints are kept, so every run has the same length and no filter edge effects.
"""

from __future__ import annotations

import numpy as np

from .hcp_data import DT
from .preprocessing import analytic_signal, bandpass, central_crop, demean, zscore

LOW = 0.027
HIGH = 0.073
FILTER_ORDER = 4
ANALYSIS_TIMEPOINTS = 800


def prepare(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the narrowband activity and its instantaneous phase (timepoints x regions)."""
    centred = demean(data)
    filtered = bandpass(centred, DT, LOW, HIGH, FILTER_ORDER, passback=True)
    scaled = zscore(filtered)
    _, phase = analytic_signal(scaled)
    return (
        central_crop(scaled, ANALYSIS_TIMEPOINTS),
        central_crop(phase, ANALYSIS_TIMEPOINTS),
    )


def prepare_phase(data: np.ndarray) -> np.ndarray:
    """Return only the instantaneous phase (timepoints x regions)."""
    return prepare(data)[1]
