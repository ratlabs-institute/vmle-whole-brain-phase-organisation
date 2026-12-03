"""Discover HCP Young Adult timeseries and describe them in catalogs.

Lists each subject's files in the HCP S3 bucket and writes one row per remote file to
data/library/hcp_young_adult/<modality>/catalog.csv, updating an existing catalog for the
queried subjects. :func:`load_catalog` reads a catalog back.

Usage
-----
    python catalog.py fmri [--subjects ID [ID ...]]
"""

import argparse

from collections.abc import Callable
from functools import partial
from pathlib import Path, PurePosixPath
import re
import sys
from typing import TypeAlias

import pandas as pd
from botocore.client import BaseClient


COMMON_DIRECTORY = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(COMMON_DIRECTORY))

import catalog_store
from s3_connection import (
    PROJECT_ROOT,
    get_s3_client,
    list_folder,
    load_credentials,
)


SOURCE_PREFIX = "HCP"
DATASET_PREFIX = "HCP_1200"
LIBRARY = PROJECT_ROOT / "data" / "library" / "hcp_young_adult"

CatalogRow: TypeAlias = dict[str, object]
KeyParser: TypeAlias = Callable[[str], CatalogRow | None]
DiscoverFunction: TypeAlias = Callable[
    [BaseClient, str, str],
    list[CatalogRow],
]


# ============================================================================
# fMRI
# ============================================================================
FMRI_RUN_PATTERN = re.compile(
    r"(?P<kind>rfMRI|tfMRI)_"
    r"(?P<task>[A-Z]+)"
    r"(?P<run_number>\d?)"
    r"(?P<field_strength>_7T)?_"
    r"(?P<phase_encoding>LR|RL|AP|PA)"
)

FMRI_SUFFIX_PATTERN = re.compile(
    r"_Atlas"
    r"(?P<high_resolution>_1\.6mm)?"
    r"(?P<msmall>_MSMAll)?"
    r"(?:_hp2000)?"
    r"(?P<cleaned>_clean)?"
    r"\.dtseries\.nii"
)

FMRI_COLUMNS = [
    "subject_id",
    "s3_key",
    "filename",
    "size_bytes",
    "last_modified",
    "field_strength",
    "paradigm",
    "task",
    "run",
    "phase_encoding",
    "alignment",
    "resolution",
    "cleaned",
]


def _classify_fmri_paradigm(kind: str, task: str) -> str:
    """Return the scientific paradigm represented by an HCP run."""
    if kind == "rfMRI":
        return "rest"
    if task.startswith("MOVIE"):
        return "movie"
    if task.startswith("RET"):
        return "retinotopy"
    return "task"


def parse_fmri_key(key: str) -> CatalogRow | None:
    """
    Parse one HCP fMRI dense-timeseries S3 key.

    Parameters
    ----------
    key : str
        Complete S3 object key.

    Returns
    -------
    dict[str, object] or None
        Catalog values, or ``None`` when the key is not a supported fMRI
        timeseries.
    """
    parts = PurePosixPath(key).parts
    if len(parts) != 6:
        return None

    dataset, subject_id, space, results, run_directory, filename = parts
    if (
        dataset != DATASET_PREFIX
        or not subject_id.isdigit()
        or space != "MNINonLinear"
        or results != "Results"
    ):
        return None

    run_match = FMRI_RUN_PATTERN.fullmatch(run_directory)
    if run_match is None or not filename.startswith(run_directory):
        return None

    suffix = filename[len(run_directory):]
    suffix_match = FMRI_SUFFIX_PATTERN.fullmatch(suffix)
    if suffix_match is None:
        return None

    run_values = run_match.groupdict()
    suffix_values = suffix_match.groupdict()
    run_number = run_values["run_number"]

    return {
        "subject_id": subject_id,
        "s3_key": key,
        "filename": filename,
        "field_strength": (
            "7T" if run_values["field_strength"] else "3T"
        ),
        "paradigm": _classify_fmri_paradigm(
            run_values["kind"],
            run_values["task"],
        ),
        "task": run_values["task"],
        "run": int(run_number) if run_number else None,
        "phase_encoding": run_values["phase_encoding"],
        "alignment": "MSMAll" if suffix_values["msmall"] else "MSMSulc",
        "resolution": (
            "1.6mm" if suffix_values["high_resolution"] else "2mm"
        ),
        "cleaned": bool(suffix_values["cleaned"]),
    }


# ============================================================================
# Discovery
# ============================================================================
def _validate_subject_id(subject_id: str) -> None:
    """Validate one HCP subject identifier."""
    if not isinstance(subject_id, str) or not subject_id.isdigit():
        raise ValueError(
            f"HCP subject ID must contain only digits: {subject_id!r}"
        )


def list_subjects(client: BaseClient, bucket: str) -> list[str]:
    """List the numeric subject identifiers in the HCP dataset."""
    listing = list_folder(client, bucket, f"{DATASET_PREFIX}/")
    return sorted(
        folder for folder in listing.folders if folder.isdigit()
    )


def _parse_objects(
    objects: pd.DataFrame,
    parser: KeyParser,
) -> list[CatalogRow]:
    """Convert supported S3 objects into complete catalog rows."""
    rows = []

    for item in objects.itertuples(index=False):
        row = parser(item.s3_key)
        if row is None:
            continue

        rows.append(
            {
                **row,
                "size_bytes": item.size_bytes,
                "last_modified": item.last_modified.isoformat(),
            }
        )

    return rows


def discover_fmri(
    client: BaseClient,
    bucket: str,
    subject_id: str,
) -> list[CatalogRow]:
    """Discover one subject's supported fMRI dense timeseries."""
    _validate_subject_id(subject_id)
    results_prefix = (
        f"{DATASET_PREFIX}/{subject_id}/MNINonLinear/Results/"
    )
    results_listing = list_folder(client, bucket, results_prefix)
    rows = []

    for run_directory in results_listing.folders:
        if FMRI_RUN_PATTERN.fullmatch(run_directory) is None:
            continue

        run_listing = list_folder(
            client,
            bucket,
            f"{results_prefix}{run_directory}/",
        )
        rows.extend(_parse_objects(run_listing.objects, parse_fmri_key))

    return rows


MODALITIES: dict[str, tuple[list[str], DiscoverFunction]] = {
    "fmri": (FMRI_COLUMNS, discover_fmri),
}


# ============================================================================
# Loading
# ============================================================================
def load_catalog(modality: str) -> pd.DataFrame:
    """
    Load one modality's catalog of remote files.

    Parameters
    ----------
    modality : str
        ``"fmri"``.

    Returns
    -------
    pd.DataFrame
        One row per remote file.
    """
    if modality not in MODALITIES:
        raise ValueError(
            f"Unknown modality {modality!r}; expected one of "
            f"{sorted(MODALITIES)}"
        )
    return catalog_store.load_catalog(
        str(LIBRARY / modality / "catalog.csv")
    )


# ============================================================================
# Command line
# ============================================================================
def _parse_arguments(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build or update an HCP Young Adult catalog."
    )
    parser.add_argument("modality", choices=MODALITIES)
    parser.add_argument(
        "--subjects",
        nargs="+",
        help="Only query these subject IDs; the default is every subject.",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """Run the HCP catalog command-line workflow."""
    options = _parse_arguments(arguments)
    columns, discover = MODALITIES[options.modality]
    credentials = load_credentials(SOURCE_PREFIX)
    client = get_s3_client(credentials)
    subjects = options.subjects
    if subjects is None:
        subjects = list_subjects(client, credentials.bucket)

    catalog_path = LIBRARY / options.modality / "catalog.csv"
    discover_subject = partial(
        discover,
        client,
        credentials.bucket,
    )

    if catalog_path.exists():
        print(
            f"Updating {options.modality} catalog for "
            f"{len(subjects)} subjects -> {catalog_path}"
        )
        failed = catalog_store.update_catalog(
            str(catalog_path),
            columns,
            subjects,
            discover_subject,
        )
    else:
        print(
            f"Building {options.modality} catalog for "
            f"{len(subjects)} subjects -> {catalog_path}"
        )
        failed = catalog_store.build_catalog(
            str(catalog_path),
            columns,
            subjects,
            discover_subject,
        )

    if failed:
        print(f"Done. {len(failed)} subjects failed: {failed}")
        return 1

    print("Done. All subjects succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
