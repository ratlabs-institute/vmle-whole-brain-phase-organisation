"""Sliding-window pairwise coupling between multiple channels."""

from __future__ import annotations

import numpy as np


def _validate_signals(signals: np.ndarray, window: int, step: int) -> np.ndarray:
    signals = np.asarray(signals)
    if signals.ndim != 2 or 0 in signals.shape:
        raise ValueError(
            f"Signals must be a non-empty timepoints-by-channels array, got shape {signals.shape}"
        )
    if not np.isfinite(signals).all():
        raise ValueError("Signals must be finite.")
    timepoints = signals.shape[0]
    if int(window) != window or window < 2:
        raise ValueError(f"Window must be an integer of at least 2, got {window}")
    if window > timepoints:
        raise ValueError(f"Window ({window}) cannot exceed the number of timepoints ({timepoints}).")
    if int(step) != step or step < 1:
        raise ValueError(f"Step must be a positive integer, got {step}")
    return signals


def sliding_window_correlation(signals: np.ndarray, window: int, step: int = 1) -> np.ndarray:
    """Return the Pearson correlation between every pair of channels in each sliding window.

    `signals` is timepoints x channels, `window` and `step` are in timepoints, and the
    result is windows x channels x channels.
    """
    signals = _validate_signals(signals, window, step)
    timepoints, channels = signals.shape
    starts = range(0, timepoints - window + 1, step)
    result = np.empty((len(starts), channels, channels))
    for index, start in enumerate(starts):
        result[index] = np.corrcoef(signals[start : start + window].T)
    return result


def sliding_window_phase_locking(phases: np.ndarray, window: int, step: int = 1) -> np.ndarray:
    """Return the phase-locking value between every pair of channels in each sliding window.

    Shapes as in `sliding_window_correlation`, with phases in radians. The value is the
    modulus of the window mean of exp(i * (phase_j - phase_i)), computed for all pairs at
    once as |U^H U| / window with U = exp(i * phases).
    """
    phases = _validate_signals(phases, window, step)
    timepoints, channels = phases.shape
    starts = range(0, timepoints - window + 1, step)
    result = np.empty((len(starts), channels, channels))
    for index, start in enumerate(starts):
        unit = np.exp(1j * phases[start : start + window])
        result[index] = np.abs(unit.conj().T @ unit) / window
    return result
