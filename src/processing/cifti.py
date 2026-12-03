"""Parcellate dense CIFTI timeseries by averaging grayordinates in regions."""

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel import cifti2


@dataclass(frozen=True)
class AtlasLabels:
    """Labels, region names, and spatial axis from one CIFTI atlas."""

    labels: np.ndarray
    names: dict[int, str]
    axis: cifti2.BrainModelAxis


# ============================================================================
# Atlas loading
# ============================================================================
def load_labels(
    path: str | Path,
) -> AtlasLabels:
    """
    Load labels, region names, and the brain axis from a CIFTI label atlas.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a ``.dlabel.nii`` file containing one label map.

    Returns
    -------
    AtlasLabels
        Integer labels per grayordinate, region names by label key, and the
        atlas brain axis.

    Raises
    ------
    ValueError
        If the file does not contain one valid integer label map.
    """
    path = Path(path)
    image = nib.load(str(path), mmap=False)
    label_data = np.asarray(image.dataobj)

    if label_data.ndim != 2 or label_data.shape[0] != 1:
        raise ValueError(
            f"Atlas must contain exactly one label map: {path}"
        )

    label_values = label_data[0]
    if label_values.size == 0:
        raise ValueError(f"Atlas contains no grayordinates: {path}")
    if not np.isfinite(label_values).all():
        raise ValueError(f"Atlas contains non-finite labels: {path}")
    if not np.equal(label_values, np.floor(label_values)).all():
        raise ValueError(f"Atlas contains non-integer labels: {path}")

    integer_range = np.iinfo(np.int32)
    if (
        label_values.min() < integer_range.min
        or label_values.max() > integer_range.max
    ):
        raise ValueError(f"Atlas labels exceed the int32 range: {path}")

    labels = label_values.astype(np.int32)
    label_axis = image.header.get_axis(0)
    brain_axis = image.header.get_axis(1)
    names = {
        int(key): value[0]
        for key, value in label_axis.label[0].items()
        if key != 0
    }

    missing_names = set(np.unique(labels)).difference({0}, names)
    if missing_names:
        raise ValueError(
            f"Atlas labels are missing region names: {sorted(missing_names)}"
        )

    return AtlasLabels(labels=labels, names=names, axis=brain_axis)


# ============================================================================
# Axis comparison
# ============================================================================
def same_axis(
    first: cifti2.BrainModelAxis,
    second: cifti2.BrainModelAxis,
) -> bool:
    """Return whether two CIFTI brain axes contain identical locations."""
    return first == second


# ============================================================================
# Parcellation
# ============================================================================
def parcellate(
    data: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Average a dense timeseries within each labeled atlas region.

    Parameters
    ----------
    data : np.ndarray
        Timeseries shaped as ``(n_timepoints, n_grayordinates)``.
    labels : np.ndarray
        One integer label per grayordinate. Label zero is excluded.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Float32 parcel timeseries and their label keys in ascending order.

    Raises
    ------
    ValueError
        If the arrays have invalid dimensions, incompatible sizes, or no
        labeled parcels.
    """
    data = np.asarray(data)
    labels = np.asarray(labels)

    if data.ndim != 2:
        raise ValueError(
            f"Timeseries data must be two-dimensional, got shape {data.shape}"
        )
    if labels.ndim != 1:
        raise ValueError(
            f"Atlas labels must be one-dimensional, got shape {labels.shape}"
        )
    if data.shape[1] != labels.size:
        raise ValueError(
            "Timeseries and atlas have different grayordinate counts: "
            f"{data.shape[1]} and {labels.size}"
        )
    if not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
        raise ValueError("Timeseries data must contain real numeric values.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Atlas labels must contain integers.")

    included = labels != 0
    label_keys, parcel_indices = np.unique(
        labels[included],
        return_inverse=True,
    )
    if label_keys.size == 0:
        raise ValueError("Atlas contains no labeled parcels.")

    parcel_sizes = np.bincount(parcel_indices)
    parcel_data = np.empty(
        (data.shape[0], label_keys.size),
        dtype=np.float32,
    )

    for timepoint, values in enumerate(data):
        parcel_sums = np.bincount(
            parcel_indices,
            weights=values[included],
            minlength=label_keys.size,
        )
        parcel_data[timepoint] = parcel_sums / parcel_sizes

    return parcel_data, label_keys
