"""
Null data for significance testing.

Two different nulls, for two different questions:

- :func:`random_shift` slides each region in time by its own amount,
  wrapping at the ends. Every region keeps its own rhythm, smoothness, and
  slow changes, while the timing between regions is replaced by that at an
  unrelated lag. Tests whether regions are coordinated beyond their own
  individual dynamics.
- :func:`phase_noise` draws fully random phases, independent across
  timepoints and regions, with no structure at all. Tests whether real
  phase data shows more structure than pure noise of the same shape would.
"""

import numpy as np


def slide(data: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """
    Slide each column of a timeseries in time, wrapping at the ends.

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.
    shifts : np.ndarray
        Integer shift of each region in timepoints; column i becomes
        ``np.roll(data[:, i], shifts[i])``.

    Returns
    -------
    np.ndarray
        The slid timeseries, with the same shape as ``data``.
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
    """
    Return data with each region independently shifted in time.

    Draws one random shift per region and applies :func:`slide`: a
    surrogate that keeps each region's own dynamics but destroys the timing
    between regions.

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as timepoints by regions.
    rng : np.random.Generator
        Source of the random shifts.

    Returns
    -------
    np.ndarray
        The shifted timeseries, with the same shape as ``data``.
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
    """
    Return fully random phases, independent across timepoints and regions.

    No narrowband structure and no relation to any real data: a baseline for
    testing whether real phase data shows more structure than pure noise of
    the same shape would.

    Parameters
    ----------
    timepoints : int
        Number of timepoints.
    regions : int
        Number of regions.
    rng : np.random.Generator
        Source of the random phases.

    Returns
    -------
    np.ndarray
        Phases in radians, shaped as timepoints by regions.
    """
    if int(timepoints) != timepoints or timepoints < 1:
        raise ValueError(
            f"Timepoints must be a positive integer, got {timepoints}"
        )
    if int(regions) != regions or regions < 1:
        raise ValueError(f"Regions must be a positive integer, got {regions}")
    return rng.uniform(-np.pi, np.pi, size=(int(timepoints), int(regions)))