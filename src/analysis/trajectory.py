"""Descriptive metrics for complex-valued oscillatory trajectories."""

from __future__ import annotations

import numpy as np

from .order_parameter import phase_velocity


def trajectory_summary(trajectory: np.ndarray, dt: float) -> dict[str, float]:
    """Summarise radius and angular frequency of one complex trajectory."""
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 1 or trajectory.size < 2 or not np.isfinite(trajectory).all():
        raise ValueError("Trajectory must be a finite one-dimensional complex array.")
    radius = np.abs(trajectory)
    angle = np.angle(trajectory)
    frequency = phase_velocity(angle, dt) / (2 * np.pi)
    dominant_frequency = dominant_frequency_hz(trajectory, dt)
    positive = float(np.mean(frequency > 0))
    mean_radius = float(radius.mean())
    mean_frequency = float(frequency.mean())
    return {
        "mean_radius": mean_radius,
        "std_radius": float(radius.std()),
        "radius_cv": float(radius.std() / mean_radius),
        "mean_frequency_hz": mean_frequency,
        "std_frequency_hz": float(frequency.std()),
        "frequency_cv": float(frequency.std() / abs(mean_frequency)),
        "dominant_frequency_hz": dominant_frequency,
        "direction_fraction": max(positive, 1.0 - positive),
    }


def dominant_frequency_hz(trajectory: np.ndarray, dt: float) -> float:
    """Return the strongest non-zero Fourier frequency in a complex trajectory."""
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 1 or trajectory.size < 2 or not np.isfinite(trajectory).all():
        raise ValueError("Trajectory must be a finite one-dimensional complex array.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Sampling interval must be positive, got {dt}")
    centred = trajectory - trajectory.mean()
    frequencies = np.fft.fftfreq(trajectory.size, d=dt)
    power = np.abs(np.fft.fft(centred)) ** 2
    nonzero = frequencies != 0
    return float(abs(frequencies[nonzero][np.argmax(power[nonzero])]))
