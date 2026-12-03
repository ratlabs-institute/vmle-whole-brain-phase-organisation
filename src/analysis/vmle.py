"""Von Mises Laplacian eigenmaps for trajectories of phase states.

This module contains only the mathematical embedding. Null models and
bandwidth selection live in :mod:`vmle_selection`, so fitting vMLE has no
filesystem side effects and makes no inferential decisions.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh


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


def _validate_kappa(kappa: float) -> float:
    """Return a positive, finite kernel bandwidth."""
    kappa = float(kappa)
    if not np.isfinite(kappa) or kappa <= 0:
        raise ValueError(f"Kappa must be positive, got {kappa}")
    return kappa


def _validate_positive_integer(value: int, name: str) -> int:
    """Return ``value`` as a positive integer."""
    if int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def phase_similarity(phases: np.ndarray) -> np.ndarray:
    """Return mean cosine similarity between every pair of phase states.

    The result is invariant to phase wrapping and to a constant phase offset
    applied independently to any region.
    """
    phases = _validate_phases(phases)
    cosine = np.cos(phases)
    sine = np.sin(phases)
    similarity = (cosine @ cosine.T + sine @ sine.T) / phases.shape[1]
    return np.clip(similarity, -1.0, 1.0)


def _validate_similarity(similarity: np.ndarray) -> np.ndarray:
    """Return a finite square similarity matrix."""
    similarity = np.asarray(similarity, dtype=float)
    if (
        similarity.ndim != 2
        or similarity.shape[0] != similarity.shape[1]
        or similarity.shape[0] < 2
    ):
        raise ValueError(
            "Similarity must be a square matrix with at least two states, "
            f"got shape {similarity.shape}"
        )
    if not np.isfinite(similarity).all():
        raise ValueError("Similarity must be finite.")
    if not np.allclose(similarity, similarity.T, atol=1e-12):
        raise ValueError("Similarity must be symmetric.")
    return similarity


def _normalised_affinity(similarity: np.ndarray, kappa: float) -> np.ndarray:
    """Return the symmetric normalised von Mises affinity matrix."""
    # The shift by one changes every affinity by the same constant relative
    # to exp(similarity / kappa). Symmetric normalisation cancels that
    # constant, while the shifted expression remains in (0, 1].
    affinity = np.exp((similarity - 1.0) / kappa)
    scale = 1.0 / np.sqrt(affinity.sum(axis=1))
    return scale[:, None] * affinity * scale[None, :]


def laplacian_eigenvalues(
    similarity: np.ndarray,
    kappa: float,
    n_values: int | None = None,
) -> np.ndarray:
    """Return the smallest non-trivial normalised-Laplacian eigenvalues.

    This lower-level function accepts precomputed phase similarity. It is
    useful in bandwidth sweeps because similarity is independent of
    ``kappa`` and therefore need only be constructed once.
    """
    similarity = _validate_similarity(similarity)
    kappa = _validate_kappa(kappa)
    n_states = similarity.shape[0]
    normalised = _normalised_affinity(similarity, kappa)

    if n_values is None:
        affinity_values = np.linalg.eigvalsh(normalised)[::-1]
    else:
        n_values = _validate_positive_integer(n_values, "Number of eigenvalues")
        if n_values + 1 >= n_states:
            raise ValueError(
                f"{n_values} non-trivial eigenvalues require more than "
                f"{n_values + 1} states, got {n_states}"
            )
        start = np.random.default_rng(0).standard_normal(n_states)
        affinity_values = eigsh(
            normalised,
            k=n_values + 1,
            which="LA",
            v0=start,
            return_eigenvectors=False,
        )[::-1]

    # The largest affinity eigenvalue is the trivial Laplacian eigenvalue 0.
    return 1.0 - affinity_values[1:]


def _laplacian_eigenpairs(
    similarity: np.ndarray,
    kappa: float,
    n_values: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return non-trivial Laplacian eigenvalues and unit eigenvectors."""
    similarity = _validate_similarity(similarity)
    kappa = _validate_kappa(kappa)
    n_states = similarity.shape[0]
    normalised = _normalised_affinity(similarity, kappa)

    if n_values is None:
        affinity_values, vectors = np.linalg.eigh(normalised)
    else:
        n_values = _validate_positive_integer(n_values, "Number of eigenvalues")
        if n_values + 1 >= n_states:
            raise ValueError(
                f"{n_values} non-trivial eigenvalues require more than "
                f"{n_values + 1} states, got {n_states}"
            )
        start = np.random.default_rng(0).standard_normal(n_states)
        affinity_values, vectors = eigsh(
            normalised,
            k=n_values + 1,
            which="LA",
            v0=start,
        )

    order = np.argsort(affinity_values)[::-1]
    affinity_values = affinity_values[order]
    vectors = vectors[:, order]
    return 1.0 - affinity_values[1:], vectors[:, 1:]


def fix_mode_handedness(embedding: np.ndarray) -> np.ndarray:
    """Give each consecutive coordinate pair the same rotation direction.

    A Laplacian eigenvector pair is invariant to reflection. This function
    reflects the second coordinate when the trajectory has negative signed
    swept area. It fixes handedness only; the angular origin remains
    arbitrary.
    """
    embedding = np.asarray(embedding, dtype=float)
    if embedding.ndim != 2 or embedding.shape[1] % 2:
        raise ValueError(
            "Embedding must contain an even number of coordinate columns, "
            f"got shape {embedding.shape}"
        )
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding must be finite.")

    oriented = embedding.copy()
    for index in range(0, oriented.shape[1], 2):
        x = oriented[:, index]
        y = oriented[:, index + 1]
        swept_area = np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])
        if swept_area < 0:
            oriented[:, index + 1] *= -1
    return oriented


def vmle_from_similarity(
    similarity: np.ndarray,
    kappa: float,
    n_modes: int,
    orient_handedness: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit vMLE from a precomputed phase-similarity matrix."""
    similarity = _validate_similarity(similarity)
    n_modes = _validate_positive_integer(n_modes, "Number of modes")
    eigenvalues, vectors = _laplacian_eigenpairs(
        similarity,
        kappa,
        n_values=2 * n_modes,
    )
    embedding = np.sqrt(similarity.shape[0]) * vectors
    if orient_handedness:
        embedding = fix_mode_handedness(embedding)
    return eigenvalues, embedding


def vmle(
    phases: np.ndarray,
    kappa: float,
    n_modes: int | None = None,
    orient_handedness: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed a phase trajectory with von Mises Laplacian eigenmaps.

    Each requested mode is represented by one consecutive eigenvector pair.
    With ``n_modes=None``, the complete non-trivial spectrum is returned.
    Handedness orientation fixes clockwise-versus-counter-clockwise ambiguity
    only; it does not align the angular origins of different modes.
    """
    phases = _validate_phases(phases)
    similarity = phase_similarity(phases)
    if n_modes is not None:
        return vmle_from_similarity(
            similarity,
            kappa,
            n_modes=n_modes,
            orient_handedness=orient_handedness,
        )

    eigenvalues, vectors = _laplacian_eigenpairs(similarity, kappa, None)
    embedding = np.sqrt(phases.shape[0]) * vectors
    paired_columns = 2 * (embedding.shape[1] // 2)
    if orient_handedness and paired_columns:
        embedding[:, :paired_columns] = fix_mode_handedness(
            embedding[:, :paired_columns]
        )
    return eigenvalues, embedding


def complex_modes(embedding: np.ndarray) -> np.ndarray:
    """Combine consecutive embedding coordinates into complex modes."""
    embedding = np.asarray(embedding, dtype=float)
    if embedding.ndim != 2 or embedding.shape[1] == 0 or embedding.shape[1] % 2:
        raise ValueError(
            "Embedding must contain a positive even number of columns, "
            f"got shape {embedding.shape}"
        )
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding must be finite.")
    return embedding[:, 0::2] + 1j * embedding[:, 1::2]


def resolution_ratios(eigenvalues: np.ndarray) -> np.ndarray:
    """Return spectral separation of each consecutive eigenvalue pair.

    For a candidate pair ``a <= b`` followed by ``c``, the ratio is
    ``(c - b) / (b - a)``. Statistical interpretation requires a shape- and
    bandwidth-matched null distribution; the raw ratio is not a universal
    significance score.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    if eigenvalues.ndim != 1 or eigenvalues.size < 3:
        raise ValueError("At least three one-dimensional eigenvalues are required.")
    if not np.isfinite(eigenvalues).all():
        raise ValueError("Eigenvalues must be finite.")
    if np.any(np.diff(eigenvalues) < -1e-12):
        raise ValueError("Eigenvalues must be ordered from smallest to largest.")

    n_modes = (eigenvalues.size - 1) // 2
    first = eigenvalues[: 2 * n_modes : 2]
    second = eigenvalues[1 : 2 * n_modes : 2]
    following = eigenvalues[2 : 2 * n_modes + 1 : 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (following - second) / (second - first)
