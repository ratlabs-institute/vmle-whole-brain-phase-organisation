"""Mean phase reduction (order parameter) of a regional phase trajectory."""


import numpy as np


def _validate_phases(phases: np.ndarray) -> np.ndarray:
    """Return phases as a finite timepoints-by-regions float array."""
    phases = np.asarray(phases, dtype=float)
    if phases.ndim != 2 or 0 in phases.shape:
        raise ValueError(
            "Phases must be a non-empty timepoints-by-regions array, "
            f"got shape {phases.shape}"
        )
    if not np.isfinite(phases).all():
        raise ValueError("Phases must be finite.")
    return phases


def mean_phase_reduction(phases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduce regional phases (timepoints x regions) to the Kuramoto order parameter.

    Returns the order R in [0, 1] and the circular mean phase in [-pi, pi] at each timepoint.
    """
    phases = _validate_phases(phases)
    resultant = np.exp(1j * phases).mean(axis=1)
    return np.abs(resultant), np.angle(resultant)


def phase_velocity(mean_phase: np.ndarray, dt: float) -> np.ndarray:
    """Return the angular velocity of a mean phase trajectory, in radians per second.

    The phase is unwrapped first, so a wrap-around counts as continuous rotation.
    The result is one value shorter than `mean_phase`.
    """
    mean_phase = np.asarray(mean_phase, dtype=float)
    if mean_phase.ndim != 1 or mean_phase.size < 2:
        raise ValueError(
            "Mean phase must be one-dimensional with two or more "
            f"timepoints, got shape {mean_phase.shape}"
        )
    if not np.isfinite(mean_phase).all():
        raise ValueError("Mean phase must be finite.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Sampling interval must be positive, got {dt}")
    return np.diff(np.unwrap(mean_phase)) / dt
