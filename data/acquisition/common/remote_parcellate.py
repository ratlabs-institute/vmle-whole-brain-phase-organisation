"""Download, parcellate, and store one dense CIFTI timeseries."""

import gc
import logging
from pathlib import Path
from typing import TypeAlias

import h5py
import nibabel as nib
import numpy as np
from nibabel import cifti2
from botocore.client import BaseClient

from processing.cifti import (
    AtlasLabels,
    load_labels,
    parcellate,
    same_axis,
)


Atlases: TypeAlias = dict[str, AtlasLabels]


# ============================================================================
# Atlases
# ============================================================================
def load_atlases(paths: dict[str, str | Path]) -> Atlases:
    """
    Load label atlases for reuse across multiple timeseries.

    Parameters
    ----------
    paths : dict[str, str or pathlib.Path]
        Atlas names mapped to their ``.dlabel.nii`` files.

    Returns
    -------
    dict
        Atlas names mapped to their labels, region names, and brain axes.
    """
    if not paths:
        raise ValueError("At least one atlas is required.")

    return {name: load_labels(path) for name, path in paths.items()}


# ============================================================================
# Download and loading
# ============================================================================
def _download_timeseries(
    client: BaseClient,
    bucket: str,
    key: str,
    path: Path,
) -> None:
    """Download one S3 object to a temporary local path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(path))


def _load_timeseries(
    path: Path,
) -> tuple[np.ndarray, cifti2.BrainModelAxis, float]:
    """Load dense timeseries data, its brain axis, and its time step."""
    # HCP headers leave pixdim empty, which makes nibabel print a harmless
    # "pixdim[1,2,3] should be non-zero" message for every file.
    logger = nib.imageglobals.logger
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        image = nib.load(str(path), mmap=False)
    finally:
        logger.setLevel(level)

    try:
        time_axis = image.header.get_axis(0)
        brain_axis = image.header.get_axis(1)
    except (AttributeError, IndexError) as error:
        raise ValueError(f"Not a valid CIFTI timeseries: {path}") from error

    if not isinstance(time_axis, cifti2.SeriesAxis):
        raise ValueError(f"CIFTI row axis is not a time series: {path}")
    if not isinstance(brain_axis, cifti2.BrainModelAxis):
        raise ValueError(f"CIFTI column axis is not a brain model: {path}")

    data = image.get_fdata(dtype=np.float32)
    if data.ndim != 2 or 0 in data.shape:
        raise ValueError(
            f"Expected a non-empty two-dimensional CIFTI timeseries, "
            f"got shape {data.shape}"
        )
    if len(time_axis) != data.shape[0] or len(brain_axis) != data.shape[1]:
        raise ValueError(
            f"CIFTI axes do not match the data shape: {path}"
        )

    time_step = float(time_axis.step)
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError(f"CIFTI time step must be positive: {path}")

    return data, brain_axis, time_step


# ============================================================================
# Parcellation and storage
# ============================================================================
def _parcellate_atlas(
    data: np.ndarray,
    brain_axis: cifti2.BrainModelAxis,
    atlas_name: str,
    atlas: AtlasLabels,
    strict_axes: bool,
    source_key: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate one atlas and return its data, label keys, and names."""
    axes_match = atlas.labels.size == data.shape[1] and (
        not strict_axes or same_axis(brain_axis, atlas.axis)
    )
    if not axes_match:
        raise ValueError(
            f"{source_key}: grayordinates do not match atlas {atlas_name}"
        )

    parcel_data, label_keys = parcellate(data, atlas.labels)
    region_names = [atlas.names[int(label_key)] for label_key in label_keys]
    return parcel_data, label_keys, region_names


def _write_output(
    path: Path,
    data: np.ndarray,
    brain_axis: cifti2.BrainModelAxis,
    time_step: float,
    source_key: str,
    atlases: Atlases,
    strict_axes: bool,
    metadata: dict[str, object],
) -> None:
    """Write all atlas results and metadata to an HDF5 file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as output_file:
        output_file.attrs.update(
            {
                **metadata,
                "s3_key": source_key,
                "tr": time_step,
                "n_timepoints": data.shape[0],
            }
        )

        for atlas_name, atlas in atlases.items():
            parcel_data, label_keys, region_names = _parcellate_atlas(
                data,
                brain_axis,
                atlas_name,
                atlas,
                strict_axes,
                source_key,
            )
            group = output_file.create_group(
                atlas_name.removesuffix(".dlabel.nii")
            )
            group.create_dataset("data", data=parcel_data)
            group.create_dataset("roi_keys", data=label_keys)
            group.create_dataset(
                "roi_names",
                data=region_names,
                dtype=h5py.string_dtype(),
            )


def _remove_temporary_files(
    paths: tuple[Path, ...],
    original_error: BaseException | None,
) -> None:
    """Remove temporary files without hiding an earlier processing error."""
    failures = []
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            failures.append((path, error))

    if not failures:
        return

    failed_paths = ", ".join(str(path) for path, _ in failures)
    message = f"Failed to remove temporary files: {failed_paths}"
    if original_error is not None:
        original_error.add_note(message)
        return

    raise RuntimeError(message) from failures[0][1]


# ============================================================================
# Public workflow
# ============================================================================
def fetch_and_parcellate(
    client: BaseClient,
    bucket: str,
    key: str,
    atlases: Atlases,
    out_path: str | Path,
    tmp_path: str | Path,
    strict_axes: bool = True,
    metadata: dict[str, object] | None = None,
) -> tuple[int, float]:
    """
    Download, parcellate, and save one dense CIFTI timeseries.

    The completed HDF5 file contains one group per atlas. Each group stores a
    ``data`` array shaped as timepoints by parcels, along with the corresponding
    ``roi_keys`` and ``roi_names``. The downloaded CIFTI file is always removed.

    Parameters
    ----------
    client : botocore.client.BaseClient
        Configured S3 client.
    bucket : str
        Source S3 bucket.
    key : str
        S3 key of the dense timeseries.
    atlases : dict
        Output from :func:`load_atlases`.
    out_path : str or pathlib.Path
        Destination HDF5 file.
    tmp_path : str or pathlib.Path
        Temporary ``.dtseries.nii`` download path.
    strict_axes : bool, default=True
        Require identical atlas and timeseries brain axes. When false, require
        only the same number of grayordinates.
    metadata : dict, optional
        Additional HDF5 file attributes.

    Returns
    -------
    tuple[int, float]
        Number of timepoints and time step in seconds.
    """
    output_path = Path(out_path)
    temporary_path = Path(tmp_path)
    partial_path = Path(f"{output_path}.partial")
    data = None
    processing_error = None

    if not atlases:
        raise ValueError("At least one atlas is required.")
    if temporary_path.resolve() in {
        output_path.resolve(),
        partial_path.resolve(),
    }:
        raise ValueError("Temporary and output paths must be different.")

    try:
        _download_timeseries(client, bucket, key, temporary_path)
        data, brain_axis, time_step = _load_timeseries(temporary_path)
        n_timepoints = data.shape[0]

        _write_output(
            partial_path,
            data,
            brain_axis,
            time_step,
            key,
            atlases,
            strict_axes,
            metadata or {},
        )
        partial_path.replace(output_path)
        return n_timepoints, time_step

    except BaseException as error:
        processing_error = error
        raise

    finally:
        data = None
        gc.collect()
        _remove_temporary_files(
            (temporary_path, partial_path),
            processing_error,
        )
