"""Null references and bandwidth selection for vMLE studies.

Independent random phases provide a reference for whether adjacent
eigenvalues form a resolved pair. Independent circular shifts of the
observed regional phase series preserve each region's temporal structure
while destroying their alignment, providing a reference for whether a pair
reflects cross-region organisation.

Nothing is cached implicitly. A study may save and reload
:class:`NullReference` objects explicitly, making reuse visible in the study
script.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .surrogates import phase_noise
from .vmle import laplacian_eigenvalues, phase_similarity, resolution_ratios


def _validate_kappas(kappas: np.ndarray) -> np.ndarray:
    kappas = np.asarray(kappas, dtype=float)
    if kappas.ndim != 1 or kappas.size == 0:
        raise ValueError("Kappas must be a non-empty one-dimensional array.")
    if not np.isfinite(kappas).all() or np.any(kappas <= 0):
        raise ValueError("Every kappa must be positive and finite.")
    if np.any(np.diff(kappas) <= 0):
        raise ValueError("Kappas must be strictly increasing.")
    return kappas


def _validate_count(value: int, name: str) -> int:
    if int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def _spectral_statistics(
    similarity: np.ndarray,
    kappas: np.ndarray,
    max_modes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return resolution ratios and upper pair eigenvalues over a grid."""
    ratios = np.empty((len(kappas), max_modes))
    pair_eigenvalues = np.empty_like(ratios)
    for index, kappa in enumerate(kappas):
        eigenvalues = laplacian_eigenvalues(
            similarity,
            float(kappa),
            n_values=2 * max_modes + 1,
        )
        ratios[index] = resolution_ratios(eigenvalues)[:max_modes]
        pair_eigenvalues[index] = eigenvalues[1 : 2 * max_modes : 2]
    return ratios, pair_eigenvalues


@dataclass(frozen=True)
class NullReference:
    """Spectral statistics from matched surrogate phase trajectories."""

    kind: str
    timepoints: int
    regions: int
    kappas: np.ndarray
    resolution_ratios: np.ndarray
    pair_eigenvalues: np.ndarray

    def __post_init__(self) -> None:
        if self.kind not in {"random_phase", "time_shift"}:
            raise ValueError(f"Unknown null-reference kind {self.kind!r}.")
        kappas = _validate_kappas(self.kappas)
        ratios = np.asarray(self.resolution_ratios, dtype=float)
        eigenvalues = np.asarray(self.pair_eigenvalues, dtype=float)
        if ratios.ndim != 3 or ratios.shape != eigenvalues.shape:
            raise ValueError(
                "Null statistics must have matching "
                "kappa-by-surrogate-by-mode shapes."
            )
        if ratios.shape[0] != len(kappas):
            raise ValueError("Null statistics do not match the kappa grid.")
        if not np.isfinite(eigenvalues).all() or np.isnan(ratios).any():
            raise ValueError("Null statistics must not contain NaN values.")

    @property
    def n_surrogates(self) -> int:
        return int(self.resolution_ratios.shape[1])

    @property
    def max_modes(self) -> int:
        return int(self.resolution_ratios.shape[2])

    def save(self, path: str | Path) -> None:
        """Save this explicitly reusable reference as a compressed NPZ."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            kind=self.kind,
            timepoints=self.timepoints,
            regions=self.regions,
            kappas=self.kappas,
            resolution_ratios=self.resolution_ratios,
            pair_eigenvalues=self.pair_eigenvalues,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NullReference":
        """Load a reference previously written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                kind=str(data["kind"]),
                timepoints=int(data["timepoints"]),
                regions=int(data["regions"]),
                kappas=data["kappas"],
                resolution_ratios=data["resolution_ratios"],
                pair_eigenvalues=data["pair_eigenvalues"],
            )


def random_phase_reference(
    timepoints: int,
    regions: int,
    kappas: np.ndarray,
    max_modes: int,
    n_surrogates: int,
    rng: np.random.Generator,
    progress: Callable[[int, int], None] | None = None,
) -> NullReference:
    """Construct the shape-matched independent-phase null reference."""
    timepoints = _validate_count(timepoints, "Timepoints")
    regions = _validate_count(regions, "Regions")
    max_modes = _validate_count(max_modes, "Maximum modes")
    n_surrogates = _validate_count(n_surrogates, "Number of surrogates")
    kappas = _validate_kappas(kappas)

    ratios = np.empty((len(kappas), n_surrogates, max_modes))
    eigenvalues = np.empty_like(ratios)
    for surrogate in range(n_surrogates):
        phases = phase_noise(timepoints, regions, rng)
        result = _spectral_statistics(phase_similarity(phases), kappas, max_modes)
        ratios[:, surrogate], eigenvalues[:, surrogate] = result
        if progress is not None:
            progress(surrogate + 1, n_surrogates)
    return NullReference(
        "random_phase", timepoints, regions, kappas, ratios, eigenvalues
    )


@dataclass(frozen=True)
class ModeScan:
    """Observed and null-referenced vMLE diagnostics over bandwidth."""

    kappas: np.ndarray
    observed_ratios: np.ndarray
    observed_pair_eigenvalues: np.ndarray
    ratio_thresholds: np.ndarray
    eigenvalue_thresholds: np.ndarray
    pair_resolved: np.ndarray
    organised: np.ndarray
    supported: np.ndarray
    order: np.ndarray

    @property
    def max_modes(self) -> int:
        return int(self.supported.shape[1])

    def records(self) -> list[dict[str, float | int | bool]]:
        """Return one serialisable record per bandwidth and candidate mode."""
        rows = []
        for kappa_index, kappa in enumerate(self.kappas):
            for mode_index in range(self.max_modes):
                rows.append(
                    {
                        "kappa": float(kappa),
                        "mode": mode_index + 1,
                        "resolution_ratio": float(
                            self.observed_ratios[kappa_index, mode_index]
                        ),
                        "resolution_threshold": float(
                            self.ratio_thresholds[kappa_index, mode_index]
                        ),
                        "pair_eigenvalue": float(
                            self.observed_pair_eigenvalues[kappa_index, mode_index]
                        ),
                        "eigenvalue_threshold": float(
                            self.eigenvalue_thresholds[kappa_index, mode_index]
                        ),
                        "pair_resolved": bool(
                            self.pair_resolved[kappa_index, mode_index]
                        ),
                        "organised": bool(self.organised[kappa_index, mode_index]),
                        "supported": bool(self.supported[kappa_index, mode_index]),
                        "supported_order": int(self.order[kappa_index]),
                        "supported_pair_count": int(
                            self.supported[kappa_index].sum()
                        ),
                    }
                )
        return rows


@dataclass(frozen=True)
class BandwidthSelection:
    """One selected bandwidth and its contiguous supporting interval."""

    kappa: float
    order: int
    interval_start: float
    interval_end: float
    grid_points: int


def order_intervals(scan: ModeScan) -> list[dict[str, float | int]]:
    """Return contiguous intervals of equal supported order."""
    rows = []
    start = 0
    for index in range(1, len(scan.kappas) + 1):
        changed = index == len(scan.kappas) or scan.order[index] != scan.order[index - 1]
        if changed:
            rows.append(
                {
                    "supported_order": int(scan.order[start]),
                    "kappa_start": float(scan.kappas[start]),
                    "kappa_end": float(scan.kappas[index - 1]),
                    "grid_points": index - start,
                }
            )
            start = index
    return rows


def select_target_order(
    scan: ModeScan,
    target_order: int,
    min_grid_points: int = 1,
) -> BandwidthSelection | None:
    """Select the first stable interval supporting at least a target order."""
    target_order = _validate_count(target_order, "Target order")
    min_grid_points = _validate_count(min_grid_points, "Minimum grid points")
    for interval in order_intervals(scan):
        if (
            int(interval["supported_order"]) >= target_order
            and int(interval["grid_points"]) >= min_grid_points
        ):
            return BandwidthSelection(
                kappa=float(interval["kappa_start"]),
                order=int(interval["supported_order"]),
                interval_start=float(interval["kappa_start"]),
                interval_end=float(interval["kappa_end"]),
                grid_points=int(interval["grid_points"]),
            )
    return None
