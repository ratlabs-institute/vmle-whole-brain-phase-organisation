"""Disk views of complex trajectories, drawn onto axes the caller creates.

The angle of each timepoint is its position around the cycle and the radius its strength,
as in R * exp(i * mean_phase) or a vMLE mode u + i * v.
"""


import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.patches import Circle


def _validate_trajectory(trajectory: np.ndarray) -> np.ndarray:
    """Return a trajectory as a finite one-dimensional complex array."""
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 1 or trajectory.size < 2:
        raise ValueError(
            "Trajectory must be one-dimensional with two or more timepoints, "
            f"got shape {trajectory.shape}"
        )
    if not np.iscomplexobj(trajectory):
        raise ValueError("Trajectory must be complex: x + i * y.")
    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectory must be finite.")
    return trajectory


def _validate_radius(radius: float) -> float:
    """Return a positive, finite disk radius."""
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError(f"Disk radius must be positive, got {radius}")
    return radius


def _prepare_disk(axes: Axes, radius: float) -> None:
    """Draw the disk outline and fit the axes around it."""
    axes.add_patch(
        Circle((0, 0), radius, fill=False, color="0.6", linewidth=1)
    )
    axes.axhline(0, color="0.9", linewidth=0.5, zorder=0)
    axes.axvline(0, color="0.9", linewidth=0.5, zorder=0)

    limit = 1.05 * radius
    axes.set_xlim(-limit, limit)
    axes.set_ylim(-limit, limit)
    axes.set_aspect("equal")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)


def draw_trajectory(
    axes: Axes,
    trajectory: np.ndarray,
    radius: float,
    point_size: float,
) -> PathCollection:
    """Draw a whole complex trajectory in a disk of the given radius, coloured by time.

    `point_size` is the matplotlib scatter size. Returns the points, which can be passed
    to `figure.colorbar` to show time.
    """
    trajectory = _validate_trajectory(trajectory)
    _prepare_disk(axes, _validate_radius(radius))
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError(f"Point size must be positive, got {point_size}")

    axes.plot(
        trajectory.real,
        trajectory.imag,
        color="0.8",
        linewidth=0.1,
        zorder=1,
    )
    return axes.scatter(
        trajectory.real,
        trajectory.imag,
        c=np.arange(trajectory.size),
        cmap="viridis",
        s=point_size,
        zorder=2,
    )
