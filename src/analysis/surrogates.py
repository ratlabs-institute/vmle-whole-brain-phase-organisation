"""Surrogate data: `random_shift` keeps each region's own dynamics and destroys the timing
between regions, and `phase_noise` gives phases with no structure at all.
"""

import numpy as np


def slide(data: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Slide each column (region) in time by its own integer shift, wrapping at the ends.

    Column i becomes `np.roll(data[:, i], shifts[i])`.
    """
    data = np.asarray(data)
    shifts = np.asarray(shifts)
    if data.ndim != 2:
        raise ValueError(
            f"Data must be a timepoints-by-regions array, got {data.shape}"
        )
    if shifts.shape != (data.shape[1],):
        raise ValueError(
            f"Give one shift per region ({data.shape[1]}), got shape "
            f"{shifts.shape}"
        )
    if not np.issubdtype(shifts.dtype, np.integer):
        raise ValueError("Shifts must be integers.")

    timepoints = np.arange(len(data))[:, None]
    rows = (timepoints - shifts[None, :]) % len(data)
    return np.take_along_axis(data, rows, axis=0)

def random_shift(data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return the data (timepoints x regions) with each region slid by its own random shift.

    Each region keeps its own dynamics, while the timing between regions is destroyed.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(
            f"Data must be a timepoints-by-regions array, got {data.shape}"
        )
    shifts = rng.integers(data.shape[0], size=data.shape[1])
    return slide(data, shifts)


def phase_noise(
    timepoints: int, regions: int, rng: np.random.Generator
) -> np.ndarray:
    """Return phases in radians (timepoints x regions), each drawn uniformly and independently."""
    if int(timepoints) != timepoints or timepoints < 1:
        raise ValueError(
            f"Timepoints must be a positive integer, got {timepoints}"
        )
    if int(regions) != regions or regions < 1:
        raise ValueError(f"Regions must be a positive integer, got {regions}")
    return rng.uniform(-np.pi, np.pi, size=(int(timepoints), int(regions)))