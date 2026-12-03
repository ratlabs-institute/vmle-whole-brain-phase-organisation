"""
Correlation matrices for activity and for phases.

References: Fisher and Lee (1983), A correlation coefficient for circular
data, Biometrika 70(2), 327-332.
"""



import numpy as np


# ============================================================================
# Validation
# ============================================================================
def _validate_samples(data: np.ndarray) -> np.ndarray:
    """Return data as a finite samples-by-variables float array."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] == 0:
        raise ValueError(
            "Data must be a samples-by-variables array with two or more "
            f"samples, got shape {data.shape}"
        )
    if not np.isfinite(data).all():
        raise ValueError("Data must be finite.")
    return data


# ============================================================================
# Correlation
# ============================================================================
def pearson_correlation(activity: np.ndarray) -> np.ndarray:
    """
    Return the Pearson correlation between every pair of columns.

    Rows = samples
    Columns = variables

    Parameters
    ----------
    activity : np.ndarray
        Real-valued signals shaped as samples by variables.

    Returns
    -------
    np.ndarray
        Symmetric variables-by-variables matrix in [-1, 1].
    """
    activity = _validate_samples(activity)
    centred = activity - activity.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    if np.any(norms == 0):
        raise ValueError(
            "Pearson correlation is undefined for constant columns."
        )

    unit = centred / norms
    return np.clip(unit.T @ unit, -1.0, 1.0)


def fisher_lee_correlation(phases: np.ndarray) -> np.ndarray:
    """
    Return the Fisher-Lee circular correlation between every pair of columns.

    Rows = samples
    Columns = variables

    Parameters
    ----------
    phases : np.ndarray
        Phases in radians, shaped as samples by variables.

    Returns
    -------
    np.ndarray
        Symmetric variables-by-variables matrix in [-1, 1].
    """
    phases = _validate_samples(phases)
    n = phases.shape[0]
    cos, sin = np.cos(phases), np.sin(phases)

    cross = cos.T @ sin
    numerator = 4 * ((cos.T @ cos) * (sin.T @ sin) - cross * cross.T)
    spread = (
        n**2
        - np.cos(2 * phases).sum(axis=0) ** 2
        - np.sin(2 * phases).sum(axis=0) ** 2
    )
    if np.any(spread <= 1e-9 * n**2):
        raise ValueError(
            "Fisher-Lee correlation is undefined for columns whose phases "
            "lie on one axis."
        )

    return np.clip(numerator / np.sqrt(np.outer(spread, spread)), -1.0, 1.0)


